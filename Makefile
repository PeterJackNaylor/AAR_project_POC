
aar:
	nextflow run main.nf -params-file $(CONFIG) -resume -profile $(PROFILE) -w /lustre/scratch/1001/u10010004/nextflow_work/work_aar

#   export PYTHONPATH=/lustre/home/u10010004/projects/giulia_aar/AAR_project_POC/src:$PYTHONPATH