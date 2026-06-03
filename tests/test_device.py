from rocm_llm_lab.device import detect_device, DeviceInfo


def test_detect_returns_deviceinfo():
    info = detect_device()
    assert isinstance(info, DeviceInfo)
    assert info.backend in ("rocm", "cuda", "cpu")
    assert info.name


def test_summary_is_string():
    info = detect_device()
    s = info.summary()
    assert isinstance(s, str)
    assert info.backend.upper() in s


def test_to_dict_roundtrip():
    info = detect_device()
    d = info.to_dict()
    assert d["backend"] == info.backend
    assert "torch_available" in d
