

dataset = file("${params.data_path}")

pyRF = "src/models/rf_training.py"
pyDT = "src/models/dt_training.py"
pyXGB = "src/models/xgb_training.py"
pyUNET = file("src/unet/optuna_unet.py")

// model_type = [("RF", pyRF), ("DT", pyDT), ("XGB", pyXGB), ("UNET", pyUNET)]
model_type = [tuple("UNET", pyUNET)]



process model_train {

    input:
        path dataset_path
        each model
    output:
        path "${name}"
        path "${name}/training.txt"

    script:
        name = model[0]
        pyfile = model[1]
        """
        python $pyfile --data $dataset_path --name ${name}
        """
}

workflow {

    main:
        model_train(dataset, model_type)
}
