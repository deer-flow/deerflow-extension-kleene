from deerflow_extension_kleene import install


def test_starter_installs_without_contributions():
    assert install(object(), {}) is None
