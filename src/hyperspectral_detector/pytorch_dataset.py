import torch
from torch.utils.data import Dataset

from hyperspectral_detector.annotations import load_annotations
from hyperspectral_detector.cube import load_hyperspectral_image

class HyperspectralDetectionDataset(Dataset):

    def __init__(
            self,
            image_dir,
            annotation_dir,
            image_ids,
            class_to_id
    ):
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir
        self.image_ids = image_ids
        self.class_to_id = class_to_id

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        image_path = self.image_dir / f"{image_id}.png"
        annotation_path = self.annotation_dir / f"{image_id}.xml"

        _, cube = load_hyperspectral_image(image_path)


        image_tensor = torch.from_numpy(cube)
        image_tensor = image_tensor.permute(2, 0, 1)
        image_tensor = image_tensor.float()

        annotations = load_annotations(annotation_path)

        boxes = []
        labels = []

        for annotation in annotations:
            boxes.append([
                annotation["xmin"],
                annotation["ymin"],
                annotation["xmax"],
                annotation["ymax"]
            ])

            labels.append(
                self.class_to_id[annotation["label"]]
            )

        boxes_tensor = torch.tensor(
            boxes,
            dtype=torch.float32
        ).reshape(-1, 4)

        labels_tensor = torch.tensor(
            labels,
            dtype=torch.int64
        )

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor
        }

        return image_tensor, target