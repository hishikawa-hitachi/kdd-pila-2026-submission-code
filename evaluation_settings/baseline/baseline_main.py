from recbole.quick_start import run_recbole

if __name__ == "__main__":
    # config_dict = {"gpu_id": 1}
    config_dict = None

    run_recbole(
        config_dict=config_dict,
        config_file_list=[
            "evaluation_settings/baseline/common.yaml",
            "evaluation_settings/baseline/amazon-prime-pantry-common.yaml",
            "evaluation_settings/baseline/amazon-prime-pantry-lightgcn.yaml",
        ],
        # config_file_list=[
        #     "evaluation_settings/baseline/common.yaml",
        #     "evaluation_settings/baseline/amazon-prime-pantry-common.yaml",
        #     "evaluation_settings/baseline/amazon-prime-pantry-sasrec-common.yaml",
        #     "evaluation_settings/baseline/amazon-prime-pantry-sasrec.yaml",
        # ],
        # config_file_list=[
        #     "evaluation_settings/baseline/common.yaml",
        #     "evaluation_settings/baseline/amazon-prime-pantry-common.yaml",
        #     "evaluation_settings/baseline/amazon-prime-pantry-sasrec-common.yaml",
        #     "evaluation_settings/baseline/amazon-prime-pantry-sasrecF.yaml",
        # ],
        # config_file_list=[
        #     "evaluation_settings/baseline/common.yaml",
        #     "evaluation_settings/baseline/ml-1m-common.yaml",
        #     "evaluation_settings/baseline/ml-1m-lightgcn.yaml",
        # ],
        # config_file_list=[
        #     "evaluation_settings/baseline/common.yaml",
        #     "evaluation_settings/baseline/ml-1m-common.yaml",
        #     "evaluation_settings/baseline/ml-1m-sasrec-common.yaml",
        #     "evaluation_settings/baseline/ml-1m-sasrec.yaml",
        # ],
        # config_file_list=[
        #     "evaluation_settings/baseline/common.yaml",
        #     "evaluation_settings/baseline/ml-1m-common.yaml",
        #     "evaluation_settings/baseline/ml-1m-sasrec-common.yaml",
        #     "evaluation_settings/baseline/ml-1m-sasrecF.yaml",
        # ],
    )
