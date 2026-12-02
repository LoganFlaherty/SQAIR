# Dataset

SQAIR uses the DriveU Traffic Light Dataset, DTLD, from Ulm University. Obtain access through the [official dataset page](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/driveu-traffic-light-dataset/) and [registration form](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/driveu-traffic-light-dataset/registration-form-dtld/).

The provider permits personal research and teaching use and prohibits disclosure of the dataset to third parties. The release contains the local project subset. The provider's terms continue to apply to those files.

## Local layout

The release dataset ZIP archives restore the locally retained Bremen and Bochum images, version 2 annotations and fifty experiment scenes. Extract every dataset archive into the project root. Alternatively, obtain the images and labels from the official provider and preserve their directory structure under `data`.

```text
data/
    Bremen/
    Bochum/
    DTLD_Labels_v2.0/
        v2.0/
            DTLD_train.json
            DTLD_test.json
```

Configure the local paths in `study.json`. The [preparation manifest](runs/caption_study/manifest.jsonl) identifies the original study observations. The [fifty scene manifest](data/experiment_scenes_50/manifest.jsonl) records the exact experiment image paths and hashes. This project used a local subset of DTLD rather than the complete dataset.

The fifty experiment scenes were also used for the automatic image quality threshold selection. Results describe this prototype evaluation. They do not establish performance on an independent test set.

The release experiment artifacts include the saved model outputs, supporting training artifacts and frame copies. The dataset archives include `data/experiment_scenes_50/index.html` and its scene images. Open that HTML file locally after extracting all archives.

## Citation

Please cite the DTLD dataset paper when using its data or reporting results. The provider specifies [DOI 10.1109/ICRA.2018.8460737](https://doi.org/10.1109/ICRA.2018.8460737).
