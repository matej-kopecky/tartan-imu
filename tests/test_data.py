import pytest

from timu.data import holdout_ids, load_index


def test_racing_holdout_is_train_recordings():
    ids = holdout_ids("racing")
    assert len(ids) == 16 and set(ids) <= set(load_index("train")["traj_id"])
    assert holdout_ids(None) == () and holdout_ids("drone_train_0001, drone_train_0002") == (
        "drone_train_0001",
        "drone_train_0002",
    )


def test_holdout_rejects_unknown_ids():
    with pytest.raises(ValueError):
        holdout_ids("drone_val_0005")
