import pytest
import web.carousel as mod

CASES = [
    ("car_pause_on_touch", (1,)),
    ("car_single_anim", (1,)),
    ("car_logical_index", (1,)),
    ("car_timer_visibility", (1,)),
    ("car_width_recalc", (1,)),
    ("car_dots_derive", (1,)),
    ("load_carousel", (1,)),
    ("build_carousel", (1,)),
    ("render_carousel", (1,)),
    ("validate_carousel", (1,)),
    ("metrics_carousel", (1,)),
    ("audit_carousel", (1,)),
    ("fallback_carousel", (1,)),
    ("determinism_carousel", (1,)),
    ("replay_carousel", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
