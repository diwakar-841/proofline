from app.rag.model_store import ModelStore, _is_numeric


def _rows(n=40):
    return [{"a": i, "b": i % 7, "y": float(i * 2)} for i in range(n)]


def test_model_cache_is_bounded():
    store = ModelStore()
    for i in range(ModelStore.MAX_MODELS + 20):
        store.get_or_train(f"t{i}", "y", _rows())
    assert len(store._cache) == ModelStore.MAX_MODELS


def test_models_for_a_deleted_table_are_forgotten():
    store = ModelStore()
    store.get_or_train("doc_gone", "y", _rows())
    store.get_or_train("doc_kept", "y", _rows())
    store.invalidate_table("doc_gone")
    assert {key[0] for key in store._cache} == {"doc_kept"}


def test_cache_hit_returns_the_same_model_object():
    store = ModelStore()
    assert store.get_or_train("t", "y", _rows()) is store.get_or_train("t", "y", _rows())


def test_non_finite_strings_are_not_numeric():
    assert _is_numeric([1, 2, 3]) is True
    assert _is_numeric(["nan", "1"]) is False
    assert _is_numeric(["inf"]) is False
