"""Script to drop users from a dataset directory for testing purpose."""

from pathlib import Path

from llmar.preprocess.user_drop import (
    get_unique_user,
    sample_from_set,
    drop_users_in_dataset_dir,
)

if __name__ == "__main__":
    dataset_dir_path = Path("./dataset/ml-1m")
    inter_file_path = (dataset_dir_path / dataset_dir_path.name).with_suffix(".inter")
    user_id_column_name = "user_id:token"

    all_users = get_unique_user(
        inter_file_path, user_id_column_name=user_id_column_name
    )
    print(f"Unique users count: {len(all_users)}")

    users_to_keep = sample_from_set(all_users, num=100)
    print(f"Users to drop count: {len(users_to_keep)}")

    drop_users_in_dataset_dir(
        dataset_dir_path=dataset_dir_path,
        users_to_keep=users_to_keep,
        user_id_column_name=user_id_column_name,
    )
