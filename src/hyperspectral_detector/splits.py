from random import Random

def split_ids(
        image_ids,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
):
        """
        Split image IDs into reproducible train, validation, and test sets.
        """

        if train_ratio + val_ratio >= 1:
            raise ValueError("train_ratio + val_ratio must be less than 1")

        shuffled_ids = list(image_ids)

        random_generator = Random(seed)
        random_generator.shuffle(shuffled_ids)

        total = len(shuffled_ids)

        train_count = round(total * train_ratio)
        val_count = round(total * val_ratio)

        train_end = train_count
        val_end = train_count + val_count

        return {
            'train': shuffled_ids[:train_end],
            'val': shuffled_ids[train_end:val_end],
            'test': shuffled_ids[val_end:],
        }