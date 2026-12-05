from h2opt.economics import crf


def test_crf_known_value():
    # 7 %, 20 years -> 0.0944
    assert abs(crf(0.07, 20) - 0.09439) < 1e-4
