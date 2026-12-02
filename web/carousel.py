"""轮播（carousel）纯逻辑模型与 15 个入口函数。

模块用一个同步的状态机 ``Carousel`` 还原真实图片轮播的运行方式，题目中
描述的六个缺陷在这里被六种机制一一对应地修掉：

1. 自动播放按交互暂停（``car_pause_on_touch``）
   手指按下即停止定时器（``interacting=True`` 时任何 tick 都不翻页），
   手指抬起再重新排期，定时器绝不会在拖动过程中把画面切走。

2. 回弹按单动画（``car_single_anim``）
   拖动距离不足阈值只启动一次回弹动画；自动播放与回弹同时触发时，
   用 ``animation_token`` 做单飞控制，正在进行的动画不会被第二个动画
   叠加推进，画面不会停在两页之间。

3. 循环按逻辑索引（``car_logical_index``）
   首尾克隆页只负责视觉过渡，跳转/点击一律换算成逻辑索引
   （``logical_index``、``logical_from_physical``），克隆动画结束后
   静默交换物理位置，索引与显示永远一致，不会一次跳两张。

4. 定时器按可见性重建（``car_timer_visibility``）
   页面进入后台时清除定时器、冻结累计时间；回到前台用新的 token
   重新排期，后台积压的 tick 全部作废，回来后不会连续快速翻页。

5. 宽度按容器重算（``car_width_recalc``）
   每页宽度是由容器宽度与每页页数派生的值，容器 resize 时重算，
   位移、阈值、克隆偏移全部跟着更新，不存在陈旧宽度。

6. 指示器按页数派生（``dots`` / ``dots_active``）
   指示点数量永远等于逻辑页数，激活点由当前逻辑索引派生，
   克隆页不产生额外的点，数量对不上的情况不可能发生。

其余 9 个函数是围绕该模型的装载、构建、渲染、校验、度量、审计、
降级、确定性与回放入口。
"""

from __future__ import annotations

import copy
import html
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

__all__ = [
    "Carousel",
    "car_pause_on_touch",
    "car_single_anim",
    "car_logical_index",
    "car_timer_visibility",
    "car_width_recalc",
    "car_dots_derive",
    "load_carousel",
    "build_carousel",
    "render_carousel",
    "validate_carousel",
    "metrics_carousel",
    "audit_carousel",
    "fallback_carousel",
    "determinism_carousel",
    "replay_carousel",
]

DEFAULT_INTERVAL = 3000          # 自动播放间隔（毫秒）
DEFAULT_ANIMATION_DURATION = 300 # 翻页/回弹动画时长（毫秒）
DEFAULT_PAGES_PER_VIEW = 1


# --------------------------------------------------------------------------- #
# 核心状态机
# --------------------------------------------------------------------------- #
@dataclass
class Carousel:
    """轮播的完整可观测状态。

    ``current`` 是逻辑页索引（0..pages-1）；``view_physical`` 仅在克隆
    过渡动画进行期间覆盖物理位置，动画结束即清空并把 ``current`` 静默
    交换到真实逻辑页。``timer_token`` 单调递增，旧定时器排期天然失效。
    """

    pages: List[Any]
    width: float = 320.0
    pages_per_view: int = DEFAULT_PAGES_PER_VIEW
    autoplay: bool = True
    interval_ms: float = DEFAULT_INTERVAL
    animation_duration_ms: float = DEFAULT_ANIMATION_DURATION
    loop: bool = True
    current: int = 0

    # 交互状态
    interacting: bool = False
    drag_start_x: float = 0.0
    drag_offset: float = 0.0

    # 单飞动画控制
    animation_token: int = 0
    animations_started: int = 0
    animation_kind: Optional[str] = None

    # 克隆过渡期间的物理位置覆盖；None 表示按 current 正常定位
    view_physical: Optional[int] = None

    # 可见性与定时器
    visible: bool = True
    hidden_since_ms: Optional[float] = None
    timer_armed: bool = False
    timer_token: int = 0
    last_tick_ms: float = 0.0
    now_ms: float = 0.0

    # 事件轨迹（回放/审计用）
    events: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.pages_per_view < 1:
            self.pages_per_view = 1
        self.current = self._clamp(self.current)
        self.last_tick_ms = float(self.now_ms)
        if self.autoplay:
            self._arm_timer("init")

    # ----- 派生量：宽度按容器重算、指示器按页数派生 ----------------------- #
    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def page_width(self) -> float:
        """每页宽度由容器宽度与每页页数派生，resize 后自动得到新值。"""
        if self.page_count == 0:
            return float(self.width)
        return float(self.width) / float(self.pages_per_view)

    @property
    def has_clones(self) -> bool:
        return bool(self.loop) and self.page_count > 1

    @property
    def clone_count(self) -> int:
        return self.pages_per_view if self.has_clones else 0

    @property
    def physical_count(self) -> int:
        return self.page_count + 2 * self.clone_count

    @property
    def physical_index(self) -> int:
        """当前物理位置：克隆过渡期间用覆盖值，否则由逻辑索引换算。"""
        if self.view_physical is not None:
            return self.view_physical
        return self.current + self.clone_count

    @property
    def logical_index(self) -> int:
        """对外唯一可信的索引，始终落在 0..page_count-1。"""
        return self.current

    @property
    def track_offset(self) -> float:
        """轨道位移（像素，负值向左）。"""
        if self.interacting:
            # 拖动中：跟随手指，阈值回弹发生在抬手之后
            return -(self.physical_index * self.page_width) + self.drag_offset
        return -(self.physical_index * self.page_width)

    @property
    def dots(self) -> List[int]:
        """指示点按页数派生：数量恒等于逻辑页数。"""
        return list(range(self.page_count))

    @property
    def dots_active(self) -> int:
        return self.logical_index

    @property
    def autoplay_armed(self) -> bool:
        return self.timer_armed

    # ----- 内部工具 ------------------------------------------------------- #
    def _clamp(self, idx: int) -> int:
        if self.page_count == 0:
            return 0
        return max(0, min(int(idx), self.page_count - 1))

    def _log(self, event: str, **payload: Any) -> None:
        self.events.append({"kind": event, "at_ms": self.now_ms, **payload})

    def _clear_timer(self, reason: str) -> None:
        self.timer_armed = False
        self.timer_token += 1  # 让任何旧排期失效
        self._log("timer_cleared", reason=reason, token=self.timer_token)

    def _arm_timer(self, reason: str) -> None:
        if not self.autoplay or not self.visible or self.page_count <= 1:
            return
        self.timer_armed = True
        self.timer_token += 1
        self.last_tick_ms = float(self.now_ms)
        self._log("timer_armed", reason=reason, token=self.timer_token,
                  interval_ms=self.interval_ms)

    def _physical_from_logical(self, logical: int) -> int:
        return logical + self.clone_count

    def _logical_from_physical(self, physical: int) -> int:
        """物理位置 -> 逻辑索引，克隆首尾正确回绕。

        轨道布局：[尾克隆 c 张][真实页 0..n-1][首克隆 c 张]，因此
        前 c 个位置对应末尾 c 张真实页，后 c 个位置对应开头 c 张。
        """
        n = self.page_count
        if n == 0:
            return 0
        if not self.has_clones:
            return self._clamp(physical)
        c = self.clone_count
        if physical < c:                       # 尾克隆区
            return n - c + physical
        if physical >= n + c:                  # 首克隆区
            return physical - (n + c)
        return self._clamp(physical - c)       # 真实页区

    # ----- 修复 1：自动播放按交互暂停 ------------------------------------- #
    def touch_start(self, x: float = 0.0) -> "Carousel":
        self.interacting = True
        self.drag_start_x = float(x)
        self.drag_offset = 0.0
        # 手指按下立即停表，拖动期间定时器不可能触发翻页
        self._clear_timer("touch_start")
        self._log("touch_start", x=x)
        return self

    def touch_move(self, x: float) -> "Carousel":
        if not self.interacting:
            # 未收到 down 的 move 视为一次新的按下序列
            self.touch_start(x)
            return self
        self.drag_offset = float(x) - self.drag_start_x
        self._log("touch_move", x=x, offset=self.drag_offset)
        return self

    def touch_end(self, x: Optional[float] = None) -> "Carousel":
        if not self.interacting:
            return self
        if x is not None:
            self.drag_offset = float(x) - self.drag_start_x
        self._settle_drag()
        # 抬手后再重新排期：交互窗口内自动播放完全静默
        self.interacting = False
        self.drag_offset = 0.0
        self._arm_timer("touch_end")
        self._log("touch_end", x=x)
        return self

    # ----- 修复 2：回弹按单动画 ------------------------------------------- #
    def _settle_drag(self) -> None:
        """根据拖动距离决定翻页还是回弹；整条路径只启动一个动画。"""
        n = self.page_count
        if n <= 1:
            # 单页没有可去的位置，无需启动任何回弹动画
            return
        threshold = self.page_width * 0.5
        delta = self.drag_offset
        direction: Optional[int]
        if delta <= -threshold:
            direction = 1   # 向左拖 -> 下一页
        elif delta >= threshold:
            direction = -1  # 向右拖 -> 上一页
        else:
            direction = None

        if direction is None:
            # 距离不足阈值：唯一一次回弹动画，自动播放不能再插进来
            self._bounce_back()
            return

        target = self.current + direction
        at_edge = target < 0 or target >= n
        if at_edge and not self.loop:
            self._bounce_back()
            return
        if at_edge:
            # 修复 3：循环按逻辑索引 —— 先落到克隆页做视觉过渡
            self._step_with_clone(direction)
        else:
            self._animate_to_physical(
                self._physical_from_logical(target),
                on_complete=lambda: setattr(self, "current", target),
                kind="drag_page",
            )

    def _bounce_back(self) -> None:
        """单次回弹动画：token 单飞保证不与任何动画叠加。"""
        self._animate_to_physical(
            self.physical_index,
            on_complete=lambda: None,
            kind="bounce",
        )

    def _animate_to_physical(
        self,
        physical: int,
        on_complete,
        kind: str,
    ) -> None:
        """启动一个动画；同刻只允许一个动画存在（单飞）。"""
        if self.animation_kind is not None:
            # 已有动画在推进：拒绝第二个动画，避免画面停在两页之间
            self._log("animation_blocked", running=self.animation_kind,
                      requested=kind)
            return
        self.animation_token += 1
        self.animation_kind = kind
        self.animations_started += 1
        self.view_physical = physical
        self._log("animation_start", anim_kind=kind, token=self.animation_token,
                 physical=physical, duration_ms=self.animation_duration_ms)
        # 同步模型里动画立即结束：执行完成回调并交出单飞锁
        on_complete()
        self.view_physical = None
        self.animation_kind = None
        self._log("animation_end", anim_kind=kind, token=self.animation_token,
                  logical=self.current)

    # ----- 修复 3：循环按逻辑索引 ----------------------------------------- #
    def _step_with_clone(self, direction: int) -> None:
        """跨越首尾时先滑到克隆页，再静默交换到真实逻辑页。

        布局：[尾克隆 0..c-1][真实页 c..c+n-1][首克隆 c+n..2c+n-1]。
        末页再向后 -> 首克隆区第一张（显示逻辑页 0）；
        首页再向前 -> 尾克隆区最后一张（显示逻辑页 n-1）。
        """
        n = self.page_count
        c = self.clone_count
        if direction == 1:
            clone_physical = n + c          # 首克隆区第一张 = 逻辑页 0
            new_logical = 0
        else:
            clone_physical = c - 1          # 尾克隆区最后一张 = 逻辑页 n-1
            new_logical = n - 1

        def _swap() -> None:
            # 视觉落在克隆页的同一瞬间，逻辑索引静默归位
            self.current = new_logical

        self._animate_to_physical(clone_physical, _swap, kind="clone_loop")

    def step(self, direction: int = 1) -> "Carousel":
        """自动播放/翻页按钮共用的推进逻辑。"""
        n = self.page_count
        if n <= 1:
            return self
        # 修复 1/2：交互中或动画进行中，自动播放不产生新动作
        if self.interacting:
            self._log("step_skipped", reason="interacting")
            return self
        if self.animation_kind is not None:
            self._log("step_skipped", reason="animating")
            return self
        target = self.current + direction
        if target < 0 or target >= n:
            if not self.loop:
                self._log("step_skipped", reason="edge_no_loop")
                return self
            self._step_with_clone(direction)
        else:
            self._animate_to_physical(
                self._physical_from_logical(target),
                lambda: setattr(self, "current", target),
                kind="page",
            )
        return self

    def click_page(self, physical: int) -> "Carousel":
        """点击任意轨道页（含克隆页）：统一换算成逻辑索引再跳转。

        点中的若是克隆页，直接把逻辑索引静默交换到对应真实页（视觉位置
        本来就是那张图），不额外播放动画；真实页才走常规位移动画。
        这样索引与显示始终一致，下一页只会翻一张。
        """
        physical = int(physical)
        logical = self._logical_from_physical(physical)
        is_clone = self.has_clones and not (
            self.clone_count <= physical < self.page_count + self.clone_count
        )
        self._log("click_page", physical=physical, logical=logical,
                  is_clone=is_clone)
        if is_clone:
            self.view_physical = None
            self.current = logical
        else:
            self.go_to(logical)
        return self

    def go_to(self, logical: int) -> "Carousel":
        target = self._clamp(logical)
        self._animate_to_physical(
            self._physical_from_logical(target),
            lambda: setattr(self, "current", target),
            kind="go_to",
        )
        return self

    # ----- 修复 4：定时器按可见性重建 ------------------------------------- #
    def set_visibility(self, visible: bool) -> "Carousel":
        visible = bool(visible)
        if visible == self.visible:
            return self
        self.visible = visible
        if visible:
            # 回前台：旧 token 全部作废，以当前时刻为起点重新排期
            self.hidden_since_ms = None
            self._arm_timer("visible")
            self._log("visible")
        else:
            # 进后台：清掉定时器并冻结，积压的 tick 不会排队执行
            self._clear_timer("hidden")
            self.hidden_since_ms = self.now_ms
            self._log("hidden")
        return self

    def tick(self, now_ms: float) -> "Carousel":
        """时钟推进。后台/交互期间只更新时钟，绝不补翻页。"""
        now_ms = float(now_ms)
        armed_token = self.timer_token
        if not self.visible:
            # 后台：定时器已重建语义下不存在，到达的 tick 直接丢弃
            self.now_ms = now_ms
            self._log("tick_dropped", reason="hidden")
            return self
        elapsed = now_ms - self.last_tick_ms
        self.now_ms = now_ms
        if not self.autoplay or self.page_count <= 1:
            return self
        if self.interacting:
            # 交互窗口内不翻页，也不累计自动播放进度
            self.last_tick_ms = now_ms
            self._log("tick_paused", reason="interacting")
            return self
        if elapsed >= self.interval_ms:
            # token 校验：可见性切换/触摸产生的旧排期在此被拦截
            if not self.timer_armed or armed_token != self.timer_token:
                self.last_tick_ms = now_ms
                self._log("tick_stale", token=armed_token,
                          current_token=self.timer_token)
                return self
            self.last_tick_ms = now_ms
            self._log("autoplay_tick", elapsed_ms=elapsed)
            self.step(1)
        return self

    # ----- 修复 5：宽度按容器重算 ----------------------------------------- #
    def resize(self, new_width: float) -> "Carousel":
        new_width = max(0.0, float(new_width))
        old = self.width
        self.width = new_width
        self._log("resize", old_width=old, new_width=new_width,
                  page_width=self.page_width)
        # page_width / track_offset / 阈值都是派生量，此刻全部随之更新
        return self

    # ----- 序列化 --------------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_count": self.page_count,
            "pages": list(self.pages),
            "width": self.width,
            "pages_per_view": self.pages_per_view,
            "page_width": self.page_width,
            "autoplay": self.autoplay,
            "interval_ms": self.interval_ms,
            "loop": self.loop,
            "current": self.current,
            "logical_index": self.logical_index,
            "physical_index": self.physical_index,
            "has_clones": self.has_clones,
            "clone_count": self.clone_count,
            "interacting": self.interacting,
            "drag_offset": self.drag_offset,
            "animating": self.animation_kind is not None,
            "animations_started": self.animations_started,
            "visible": self.visible,
            "autoplay_armed": self.autoplay_armed,
            "timer_armed": self.timer_armed,
            "timer_token": self.timer_token,
            "track_offset": self.track_offset,
            "dots": self.dots,
            "dots_active": self.dots_active,
            "events": list(self.events),
        }


# --------------------------------------------------------------------------- #
# 输入适配
# --------------------------------------------------------------------------- #
def _coerce(state: Any) -> Carousel:
    """把 int / dict / Carousel 统一成 Carousel。"""
    if isinstance(state, Carousel):
        return state
    if isinstance(state, dict):
        kwargs = dict(state)
        pages = kwargs.pop("pages", None)
        if pages is None:
            pages = [f"page-{i}" for i in range(int(kwargs.pop("page_count", 4)))]
        return Carousel(pages=list(pages), **kwargs)
    if isinstance(state, int) and not isinstance(state, bool):
        if state < 1:
            raise ValueError(f"页数必须为正整数，收到 {state}")
        return Carousel(pages=[f"page-{i}" for i in range(state)])
    raise TypeError(f"无法从 {type(state).__name__} 构造 Carousel")


# --------------------------------------------------------------------------- #
# 六个修复入口
# --------------------------------------------------------------------------- #
def car_pause_on_touch(state: Any, action: str = "start",
                       x: float = 0.0) -> Carousel:
    """修复 1：自动播放按交互暂停。

    action: ``start`` 按下停表 / ``move`` 拖动 / ``end`` 抬手重新排期。
    交互期间定时器不触发任何翻页。
    """
    car = _coerce(state)
    if action == "start":
        car.touch_start(x)
    elif action == "move":
        car.touch_move(x)
    elif action == "end":
        car.touch_end(x)
    else:
        raise ValueError(f"未知触摸动作: {action!r}")
    return car


def car_single_anim(state: Any, drag_distance: Optional[float] = None,
                    start_x: float = 0.0) -> Carousel:
    """修复 2：回弹按单动画。

    模拟一次完整拖动；距离不足阈值时只有一次回弹动画，且自动播放
    无法在动画期间叠加第二个动画（单飞 token 拦截）。
    """
    car = _coerce(state)
    car.touch_start(start_x)
    if drag_distance is not None:
        car.touch_move(start_x + float(drag_distance))
    before = car.animations_started
    car.touch_end(start_x + (float(drag_distance) if drag_distance is not None else 0.0))
    # 抬手这一轮最多新增一个动画
    assert car.animations_started - before <= 1
    return car


def car_logical_index(state: Any, physical: Optional[int] = None) -> Carousel:
    """修复 3：循环按逻辑索引。

    给定物理位置（可指向首尾克隆页），点击/跳转后逻辑索引与显示一致；
    不传 physical 时从末页执行一次向前循环（经首克隆）回到首页验证回绕。
    """
    car = _coerce(state)
    if physical is None:
        car.current = car.page_count - 1  # 站在末页
        car.step(1)                       # 经首克隆回到首页
    else:
        car.click_page(physical)
    return car


def car_timer_visibility(state: Any, hidden_ms: float = 10000.0,
                         interval_ms: Optional[float] = None) -> Carousel:
    """修复 4：定时器按可见性重建。

    进后台清表、后台 tick 全部丢弃；回前台用新 token 重建定时器，
    积压时间不补发，不会连续快速翻页。
    """
    car = _coerce(state)
    if interval_ms is not None:
        car.interval_ms = float(interval_ms)
    t0 = car.now_ms
    car.set_visibility(False)
    # 后台期间即使收到大量时钟推进，也一次都不会翻页
    for i in range(1, 6):
        car.tick(t0 + i * (hidden_ms / 5.0))
    pages_before = car.current
    car.set_visibility(True)
    # 回来后的第一个 tick 间隔不足，不应补翻
    car.tick(car.now_ms + car.interval_ms * 0.5)
    assert car.current == pages_before
    return car


def car_width_recalc(state: Any, new_width: float = 640.0) -> Carousel:
    """修复 5：容器宽度变化后每页宽度立即重算，位移与阈值同步更新。"""
    car = _coerce(state)
    car.resize(new_width)
    expected = new_width / car.pages_per_view
    assert abs(car.page_width - expected) < 1e-9
    return car


def car_dots_derive(state: Any) -> Dict[str, Any]:
    """修复 6：指示器按页数派生——点数恒等于逻辑页数，克隆不产点。"""
    car = _coerce(state)
    assert len(car.dots) == car.page_count
    assert car.dots_active == car.logical_index
    return {
        "dots": car.dots,
        "active": car.dots_active,
        "page_count": car.page_count,
        "carousel": car,
    }


# --------------------------------------------------------------------------- #
# 生命周期入口
# --------------------------------------------------------------------------- #
def load_carousel(source: Any) -> Dict[str, Any]:
    """装载：把 int/dict/Carousel 源数据标准化为可运行状态并启动定时器。"""
    car = _coerce(source)
    car._log("load")
    if car.autoplay and not car.autoplay_armed:
        car._arm_timer("load")
    return {
        "ok": True,
        "page_count": car.page_count,
        "carousel": car,
        "state": car.to_dict(),
    }


def build_carousel(source: Any) -> Dict[str, Any]:
    """构建：输出轮播的结构化描述（轨道、克隆、指示点、定时器配置）。"""
    car = _coerce(source)
    return {
        "ok": True,
        "page_count": car.page_count,
        "clone_count": car.clone_count,
        "physical_count": car.physical_count,
        "page_width": car.page_width,
        "track_offset": car.track_offset,
        "dots": car.dots,
        "dots_active": car.dots_active,
        "autoplay": car.autoplay,
        "interval_ms": car.interval_ms,
        "visible": car.visible,
        "carousel": car,
    }


def render_carousel(source: Any) -> str:
    """渲染：输出一段自包含的 HTML 轮播结构（含克隆页与指示点）。"""
    car = _coerce(source)

    def _track_children() -> List[str]:
        n = car.page_count
        if not car.has_clones:
            return [f'<div class="car-slide" data-logical="{i}">{html.escape(str(p))}</div>'
                    for i, p in enumerate(car.pages)]
        c = car.clone_count
        children: List[str] = []
        # 尾克隆（放在最前）
        for k in range(c):
            src = (n - c + k) % n
            children.append(
                f'<div class="car-slide car-clone" data-clone="tail" '
                f'data-logical="{src}">{html.escape(str(car.pages[src]))}</div>')
        for i, p in enumerate(car.pages):
            children.append(
                f'<div class="car-slide" data-logical="{i}">'
                f'{html.escape(str(p))}</div>')
        # 首克隆（放在最后）
        for k in range(c):
            src = k % n
            children.append(
                f'<div class="car-slide car-clone" data-clone="head" '
                f'data-logical="{src}">{html.escape(str(car.pages[src]))}</div>')
        return children

    dots_html = "".join(
        f'<span class="car-dot{" active" if i == car.dots_active else ""}" '
        f'data-index="{i}"></span>' for i in car.dots
    )
    track = "".join(_track_children())
    return (
        f'<div class="carousel" data-width="{car.width:g}" '
        f'data-page-width="{car.page_width:g}" '
        f'data-interval="{car.interval_ms:g}" '
        f'data-autoplay="{str(car.autoplay).lower()}" '
        f'data-visible="{str(car.visible).lower()}">'
        f'<div class="car-track" style="transform:translateX({car.track_offset:g}px)">'
        f'{track}</div>'
        f'<div class="car-dots">{dots_html}</div>'
        f'</div>'
    )


def validate_carousel(source: Any) -> Dict[str, Any]:
    """校验：检查全部不变量，返回问题列表；无问题即 valid=True。"""
    car = _coerce(source)
    errors: List[str] = []
    if car.page_count == 0:
        errors.append("pages 为空")
    if not (0 <= car.current < max(1, car.page_count)):
        errors.append("current 越界")
    if car.pages_per_view < 1:
        errors.append("pages_per_view 必须 >= 1")
    if car.width < 0:
        errors.append("容器宽度不能为负")
    if car.interval_ms <= 0:
        errors.append("自动播放间隔必须为正")
    if len(car.dots) != car.page_count:
        errors.append("指示点数量与页数不一致")
    if car.dots_active != car.logical_index:
        errors.append("激活指示点与逻辑索引不一致")
    if not (0 <= car.physical_index < max(1, car.physical_count)):
        errors.append("物理索引越界")
    if car.interacting and car.autoplay_armed:
        errors.append("交互期间定时器仍处于 armed 状态")
    if not car.visible and car.autoplay_armed and car.autoplay:
        errors.append("后台期间定时器未清除")
    if not car.interacting and car.view_physical is None and car.animation_kind is None:
        expected_offset = -(car.physical_index * car.page_width)
        if abs(car.track_offset - expected_offset) > 1e-9:
            errors.append("轨道位移与物理索引不一致")
    return {"ok": not errors, "valid": not errors, "errors": errors,
            "carousel": car}


def metrics_carousel(source: Any) -> Dict[str, Any]:
    """度量：输出一组纯数值/布尔指标，供监控与测试断言。"""
    car = _coerce(source)
    return {
        "page_count": car.page_count,
        "physical_count": car.physical_count,
        "clone_count": car.clone_count,
        "logical_index": car.logical_index,
        "physical_index": car.physical_index,
        "page_width": car.page_width,
        "track_offset": car.track_offset,
        "dots_count": len(car.dots),
        "dots_active": car.dots_active,
        "autoplay_armed": car.autoplay_armed,
        "interacting": car.interacting,
        "visible": car.visible,
        "animations_started": car.animations_started,
        "event_count": len(car.events),
        "carousel": car,
    }


def audit_carousel(source: Any) -> List[Dict[str, Any]]:
    """审计：对六条修复规则逐条做行为探针，返回通过/失败明细。"""
    base = _coerce(source)
    # 探针需要多页、可循环、可自动播放的环境；输入不满足时用同配置补足
    if base.page_count < 3:
        base = Carousel(pages=list(range(5)), interval_ms=base.interval_ms,
                        width=base.width, pages_per_view=base.pages_per_view)
    findings: List[Dict[str, Any]] = []

    # 规则 1：触摸期间自动播放不翻页
    p = copy.deepcopy(base)
    p.touch_start(0)
    p.tick(p.now_ms + p.interval_ms + 1)
    findings.append({
        "rule": "pause_on_touch",
        "passed": p.interacting and not p.autoplay_armed and p.current == 0,
    })

    # 规则 2：小幅拖动只产生一次回弹动画
    p = copy.deepcopy(base)
    before = p.animations_started
    car_single_anim(p, drag_distance=p.page_width * 0.2)
    kinds = [e.get("kind") for e in p.events]
    findings.append({
        "rule": "single_anim",
        "passed": p.animations_started - before == 1
        and kinds.count("animation_start") == 1,
    })

    # 规则 3：末页循环后逻辑索引回到 0，且与显示一致
    p = copy.deepcopy(base)
    car_logical_index(p)
    findings.append({
        "rule": "logical_index",
        "passed": p.logical_index == 0 and p.view_physical is None
        and p.animation_kind is None,
    })

    # 规则 4：后台积压 tick 不翻页，回前台重新排期
    p = copy.deepcopy(base)
    token_before = p.timer_token
    car_timer_visibility(p, hidden_ms=p.interval_ms * 5)
    findings.append({
        "rule": "timer_visibility",
        "passed": p.current == 0 and p.timer_token > token_before and p.visible,
    })

    # 规则 5：resize 后页宽随容器派生
    p = copy.deepcopy(base)
    new_w = p.width * 2
    car_width_recalc(p, new_width=new_w)
    findings.append({
        "rule": "width_recalc",
        "passed": abs(p.page_width - new_w / p.pages_per_view) < 1e-9,
    })

    # 规则 6：指示点数量恒等于页数，激活点等于逻辑索引
    p = copy.deepcopy(base)
    d = car_dots_derive(p)
    findings.append({
        "rule": "dots_derive",
        "passed": len(d["dots"]) == p.page_count and d["active"] == p.logical_index,
    })

    return findings


def fallback_carousel(source: Any) -> Dict[str, Any]:
    """降级：任何异常输入都退化为单页静态轮播，绝不抛出。"""
    try:
        car = _coerce(source)
        if car.page_count == 0:
            raise ValueError("空 pages")
    except Exception as exc:  # 降级路径必须兜底一切
        car = Carousel(pages=["fallback"], autoplay=False, loop=False)
        return {"ok": False, "degraded": True, "reason": str(exc),
                "carousel": car, "state": car.to_dict()}
    return {"ok": True, "degraded": False, "carousel": car,
            "state": car.to_dict()}


def determinism_carousel(source: Any) -> Dict[str, Any]:
    """确定性：同一输入跑两次相同事件序列，最终状态必须逐字段一致。"""
    def _run() -> Dict[str, Any]:
        c = _coerce(copy.deepcopy(source) if not isinstance(source, int) else source)
        c.touch_start(0)
        c.touch_move(-c.page_width * 0.8)
        c.touch_end(-c.page_width * 0.8)
        c.tick(c.now_ms + c.interval_ms + 1)
        c.set_visibility(False)
        c.tick(c.now_ms + c.interval_ms * 4)
        c.set_visibility(True)
        c.resize(c.width * 1.5)
        return c.to_dict()

    a, b = _run(), _run()
    return {"ok": a == b, "deterministic": a == b, "state": a}


def replay_carousel(source: Any, events: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """回放：按事件清单驱动状态机，返回最终状态与逐步轨迹。"""
    car = _coerce(source)
    if events is None:
        events = [
            {"type": "touch_start", "x": 0},
            {"type": "touch_move", "x": -50},
            {"type": "touch_end", "x": -50},
            {"type": "tick", "at_ms": car.interval_ms + 1},
            {"type": "hide"},
            {"type": "tick", "at_ms": car.interval_ms * 5},
            {"type": "show"},
            {"type": "resize", "width": car.width * 2},
        ]

    trace: List[Dict[str, Any]] = []
    applied = 0
    for ev in events:
        et = ev.get("type")
        if et == "touch_start":
            car.touch_start(ev.get("x", 0))
        elif et == "touch_move":
            car.touch_move(ev.get("x", 0))
        elif et == "touch_end":
            car.touch_end(ev.get("x"))
        elif et == "tick":
            car.tick(ev.get("at_ms", car.now_ms))
        elif et == "hide":
            car.set_visibility(False)
        elif et == "show":
            car.set_visibility(True)
        elif et == "resize":
            car.resize(ev.get("width", car.width))
        elif et == "step":
            car.step(ev.get("direction", 1))
        elif et == "go_to":
            car.go_to(ev.get("index", 0))
        elif et == "click":
            car.click_page(ev.get("physical", car.physical_index))
        else:
            # 未知事件不致命：跳过并记录
            trace.append({"event": ev, "skipped": True})
            continue
        applied += 1
        trace.append({
            "event": ev,
            "logical_index": car.logical_index,
            "physical_index": car.physical_index,
            "interacting": car.interacting,
            "visible": car.visible,
            "armed": car.autoplay_armed,
        })

    return {
        "ok": True,
        "applied": applied,
        "final": car.to_dict(),
        "trace": trace,
        "carousel": car,
    }
