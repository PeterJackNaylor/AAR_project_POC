

output = "outputs_${params.name}"
dataset = file("${params.data_path}")

pyRF = file("src/tabular/base.py")
pyDT = file("src/tabular/base.py")
pyXGB = file("src/tabular/base.py")
pyUNET = file("src/unet/optuna_unet.py")

// model_type = [tuple("RF", pyRF), tuple("DT", pyDT), tuple("XGB", pyXGB), tuple("UNET", pyUNET)]
model_img = [tuple("UNET", pyUNET)]
model_tab = [tuple("RF", pyRF), tuple("DT", pyDT), tuple("XGB", pyXGB)]
model_tab = [tuple("DT", pyDT)]
transforms = ["pca", "raw"] // "pca_cat",

py_img_to_table = file("src/tabular/from_img_to_tab.py")
keys = "s3" // if we do different windows

process from_img_to_table {
    queue 'cpu_std'
    clusterOptions "-l select=1:ncpus=49:mem=192gb -l walltime=24:00:00"
    input:
        path pyfile
        path dataset_path
        val key
    output:
        path "data_${key}"

    script:
        """
        python $pyfile --data $dataset_path --key ${key}
        """
}


process tabular_model {
    queue 'cpu_std'
    publishDir "${output}/${keys}/${name}", mode: 'copy'
    clusterOptions "-l select=1:ncpus=49:mem=192gb -l walltime=24:00:00"
    input:
        path dataset_path
        each model
    output:
        path "${name}.pkl"
        path "${name}_*.pkl"
        path "${name}.csv"

    script:
        name = model[0]
        pyfile = model[1]
        """
        python $pyfile --data $dataset_path --model ${name}
        """
}

process img_model {
    publishDir "${output}/${name}_${transform}", mode: 'copy'
    queue 'gpu4_std'
    clusterOptions "-l select=1:ncpus=24:ngpus=1:mem=80gb -l walltime=24:00:00"

    input:
        path dataset_path
        each model
        each transform
    output:
        path "${name}_${transform}.pth"
        path "${name}_${transform}_*.pkl"
        path "${name}_${transform}.csv"
        path "*.csv"
        path "multiple"

    script:
        name = model[0]
        pyfile = model[1]
        """
        python $pyfile --data $dataset_path --name $name --transform $transform
        """
}

workflow {

    main:
        from_img_to_table(py_img_to_table, dataset, keys)
        tabular_model(from_img_to_table.output, model_tab)
        img_model(dataset, model_img, transforms)
        
    emit:
        img_model.out[2].concat(tabular_model.out[2]).collectFile(name: "${output}/performance.csv", skip: 1, keepHeader: true)
}
