import csv
from pathlib import Path
import random
from typing import TypeVar, Optional
import shutil


def get_unique_user(
    inter_file_path: Path, user_id_column_name: str = "user_id:token"
) -> set[str]:
    unique_users = set[str]()

    with open(inter_file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")

        # Process header
        header = next(reader)
        user_id_index = header.index(user_id_column_name)
        # print(header) # ['user_id:token', 'item_id:token', ...]

        for row in reader:
            if row:  # Handle blank lines
                unique_users.add(row[user_id_index])

    return unique_users


T = TypeVar("T")


def sample_from_set(
    input_set: set[T], num: int = 100, ratio: Optional[float] = None
) -> set[T]:
    if ratio is not None:
        num = int(len(input_set) * ratio)  # Calculate the number to extract as an integer

    # random.sample returns a list, but cast to set() if a set is needed
    # It's safe to convert input_set to list() or tuple() before passing
    sampled_list = random.sample(tuple(input_set), num)
    return set(sampled_list)


def drop_users(
    inter_file_path: Path,
    users_to_keep: set[str],
    inter_output_file_path: Path,
    user_id_column_name: str = "user_id:token",
    user_file_path: Optional[Path] = None,
    user_output_file_path: Optional[Path] = None,
):
    with (
        open(inter_file_path, "r", encoding="utf-8") as infile,
        open(inter_output_file_path, "w", encoding="utf-8", newline="") as outfile,
    ):
        reader = csv.reader(infile, delimiter="\t")
        writer = csv.writer(outfile, delimiter="\t")

        # Process header
        header = next(reader)
        writer.writerow(header)
        user_id_index = header.index(user_id_column_name)

        for row in reader:
            if row and row[user_id_index] in users_to_keep:  # Handle blank lines
                writer.writerow(row)

    if not user_file_path or not user_output_file_path:
        return

    with (
        open(user_file_path, "r", encoding="utf-8") as user_infile,
        open(user_output_file_path, "w", encoding="utf-8", newline="") as user_outfile,
    ):
        reader = csv.reader(user_infile, delimiter="\t")
        writer = csv.writer(user_outfile, delimiter="\t")

        # Process header
        header = next(reader)
        writer.writerow(header)
        user_id_index = header.index(user_id_column_name)

        for row in reader:
            if row and row[user_id_index] in users_to_keep:  # Handle blank lines
                writer.writerow(row)


def get_dataset(dataset_dir_path: Path) -> tuple[Path, Optional[Path]]:
    dir_name = dataset_dir_path.name
    inter_file_path = (dataset_dir_path / dir_name).with_suffix(".inter")
    user_file_path = (dataset_dir_path / dir_name).with_suffix(".user")
    if not inter_file_path.exists():
        raise FileNotFoundError(f"Interaction file not found: {inter_file_path}")
    if not user_file_path.exists():
        return inter_file_path, None
    else:
        return inter_file_path, user_file_path


def drop_users_in_dataset_dir(
    dataset_dir_path: Path,
    users_to_keep: set[str],
    user_id_column_name: str = "user_id:token",
):
    inter_file_path, user_file_path = get_dataset(dataset_dir_path)
    tail = f"-keep{len(users_to_keep)}users"

    output_dir = inter_file_path.parent.with_stem(inter_file_path.parent.name + tail)

    output_dir.mkdir()

    inter_output_file_path = (output_dir / inter_file_path.name).with_stem(
        inter_file_path.stem + tail
    )
    if user_file_path:
        user_output_file_path = (output_dir / user_file_path.name).with_stem(
            user_file_path.stem + tail
        )
    else:
        user_output_file_path = None

    drop_users(
        inter_file_path=inter_file_path,
        users_to_keep=users_to_keep,
        inter_output_file_path=inter_output_file_path,
        user_id_column_name=user_id_column_name,
        user_file_path=user_file_path,
        user_output_file_path=user_output_file_path,
    )

    item_file_path_candidate = (dataset_dir_path / dataset_dir_path.name).with_suffix(
        ".item"
    )
    if item_file_path_candidate.exists():
        item_output_file_path = (output_dir / item_file_path_candidate.name).with_stem(
            item_file_path_candidate.stem + tail
        )
        shutil.copyfile(item_file_path_candidate, item_output_file_path)
