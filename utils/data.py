from __future__ import annotations

from torch.utils.data import DataLoader

from utils.common import get_dataset


def load_phase_sample(
    dataset_name: str,
    data_dir: str,
    image_size: int,
    split: str,
    sample_index: int,
    batch_size: int,
    cdtype,
):
    _, _, _, class_names, dst_train, _, testloader, trainloader, _ = get_dataset(
        dataset=dataset_name,
        data_path=data_dir,
        batch_size=batch_size,
        im_size=(image_size, image_size),
        validation_size=0.1,
        complexify=True,
        force_gray=True,
        phase_mode="signed_pi",
    )

    if split == "train":
        dataset = trainloader.dataset if trainloader is not None else dst_train
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    else:
        loader = testloader

    seen = 0
    for images, labels in loader:
        batch_count = images.shape[0]
        if seen + batch_count <= sample_index:
            seen += batch_count
            continue

        local_index = sample_index - seen
        x = images[local_index].to(dtype=cdtype)
        if x.ndim == 3 and x.shape[0] == 1:
            x = x[0]
        elif x.ndim == 3:
            x = x.mean(dim=0)

        label_idx = int(labels[local_index])
        label_name = class_names[label_idx] if label_idx < len(class_names) else str(label_idx)
        return x.reshape(1, image_size * image_size), label_name

    raise ValueError(f"sample_index={sample_index} is out of range for {dataset_name} {split} split.")


def iter_phase_samples(
    dataset_name: str,
    data_dir: str,
    image_size: int,
    split: str,
    sample_indices: list[int],
    batch_size: int,
    cdtype,
):
    _, _, _, class_names, dst_train, _, testloader, trainloader, _ = get_dataset(
        dataset=dataset_name,
        data_path=data_dir,
        batch_size=batch_size,
        im_size=(image_size, image_size),
        validation_size=0.1,
        complexify=True,
        force_gray=True,
        phase_mode="signed_pi",
    )

    if split == "train":
        dataset = trainloader.dataset if trainloader is not None else dst_train
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    else:
        loader = testloader

    pending = sorted(int(idx) for idx in sample_indices)
    if not pending:
        return

    seen = 0
    target_ptr = 0
    for images, labels in loader:
        batch_count = images.shape[0]
        batch_start = seen
        batch_end = seen + batch_count

        while target_ptr < len(pending) and batch_start <= pending[target_ptr] < batch_end:
            local_index = pending[target_ptr] - batch_start
            x = images[local_index].to(dtype=cdtype)
            if x.ndim == 3 and x.shape[0] == 1:
                x = x[0]
            elif x.ndim == 3:
                x = x.mean(dim=0)

            label_idx = int(labels[local_index])
            label_name = class_names[label_idx] if label_idx < len(class_names) else str(label_idx)
            yield pending[target_ptr], x.reshape(1, image_size * image_size), label_name
            target_ptr += 1

        seen = batch_end
        if target_ptr >= len(pending):
            return

    missing = pending[target_ptr:]
    raise ValueError(f"Sample indices out of range for {dataset_name} {split} split: {missing}")
