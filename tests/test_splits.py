from hyperspectral_detector.splits import split_ids


def test_split_ids_creates_separate_reproducible_sets():
    image_ids = [str(number) for number in range(20)]

    first_split = split_ids(image_ids, seed=42)
    second_split = split_ids(image_ids, seed=42)

    assert len(first_split["train"]) == 16
    assert len(first_split["val"]) == 2
    assert len(first_split["test"]) == 2

    assert first_split == second_split

    train_ids = set(first_split["train"])
    val_ids = set(first_split["val"])
    test_ids = set(first_split["test"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

