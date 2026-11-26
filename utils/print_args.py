def _print_section(title, *rows):
    print(f"\033[1m{title}\033[0m")
    for row in rows:
        columns = [f"{label + ':':<22}{value}" for label, value in row]
        print("  " + "  ".join(f"{column:<42}" for column in columns).rstrip())
    print()


def _print_overview(args):
    _print_section(
        "Basic Config",
        (("Task Name", args.task_name), ("Is Training", int(args.is_training))),
        (("Model ID", args.model_id), ("Model", args.model)),
    )
    if args.model == "HGE_KAN_2":
        _print_section("Source Config", (("Source stage", args.source_stage),))
    _print_section(
        "Data Loader",
        (("Data", args.data), ("Features", args.features)),
        (("Data Path", args.data_path), ("Target", args.target)),
        (("Freq", args.freq),),
        (("Root Path", args.root_path),),
        (("Checkpoints", args.checkpoints),),
    )
    if args.task_name in ("long_term_forecast", "short_term_forecast"):
        _print_section(
            "Forecasting Task",
            (("Seq Len", args.seq_len), ("Label Len", args.label_len)),
            (("Pred Len", args.pred_len), ("Seasonal Patterns", args.seasonal_patterns)),
            (("Inverse", int(args.inverse)),),
        )


def print_staged_forecast_args(args, *, model_rows, run_rows, gpu_rows):
    print("Args in experiment:")
    _print_overview(args)
    _print_section("Model Parameters", *model_rows)
    _print_section("Run Parameters", *run_rows)
    _print_section("GPU", *gpu_rows)


def print_args(args):
    _print_overview(args)

    if args.task_name == 'imputation':
        print("\033[1m" + "Imputation Task" + "\033[0m")
        print(f'  {"Mask Rate:":<20}{args.mask_rate:<20}')
        print()

    if args.task_name == 'anomaly_detection':
        print("\033[1m" + "Anomaly Detection Task" + "\033[0m")
        print(f'  {"Anomaly Ratio:":<20}{args.anomaly_ratio:<20}')
        print()

    print("\033[1m" + "Model Parameters" + "\033[0m")
    print(f'  {"Top k:":<20}{args.top_k:<20}{"Num Kernels:":<20}{args.num_kernels:<20}')
    print(f'  {"Enc In:":<20}{args.enc_in:<20}{"Dec In:":<20}{args.dec_in:<20}')
    print(f'  {"C Out:":<20}{args.c_out:<20}{"d model:":<20}{args.d_model:<20}')
    print(f'  {"n heads:":<20}{args.n_heads:<20}{"e layers:":<20}{args.e_layers:<20}')
    print(f'  {"d layers:":<20}{args.d_layers:<20}{"d FF:":<20}{args.d_ff:<20}')
    print(f'  {"Moving Avg:":<20}{args.moving_avg:<20}{"Factor:":<20}{args.factor:<20}')
    print(f'  {"Distil:":<20}{args.distil:<20}{"Dropout:":<20}{args.dropout:<20}')
    print(f'  {"Embed:":<20}{args.embed:<20}{"Activation:":<20}{args.activation:<20}')
    print()

    print("\033[1m" + "Run Parameters" + "\033[0m")
    print(f'  {"Num Workers:":<20}{args.num_workers:<20}{"Itr:":<20}{args.itr:<20}')
    print(f'  {"Train Epochs:":<20}{args.train_epochs:<20}{"Batch Size:":<20}{args.batch_size:<20}')
    print(f'  {"Patience:":<20}{args.patience:<20}{"Learning Rate:":<20}{args.learning_rate:<20}')
    print(f'  {"Des:":<20}{args.des:<20}{"Loss:":<20}{args.loss:<20}')
    print(f'  {"Lradj:":<20}{args.lradj:<20}{"Use Amp:":<20}{args.use_amp:<20}')
    print()

    print("\033[1m" + "GPU" + "\033[0m")
    print(f'  {"Use GPU:":<20}{args.use_gpu:<20}{"GPU:":<20}{args.gpu:<20}')
    print(f'  {"Use Multi GPU:":<20}{args.use_multi_gpu:<20}{"Devices:":<20}{args.devices:<20}')
    print()

    print("\033[1m" + "De-stationary Projector Params" + "\033[0m")
    p_hidden_dims_str = ', '.join(map(str, args.p_hidden_dims))
    print(f'  {"P Hidden Dims:":<20}{p_hidden_dims_str:<20}{"P Hidden Layers:":<20}{args.p_hidden_layers:<20}') 
    print()
