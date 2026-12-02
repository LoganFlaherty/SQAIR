# Third party models and data

SQAIR uses pretrained components supplied by their respective authors. Release packaging does not replace their original terms.

## Language models

The journal models adapt [Google T5 Efficient Tiny](https://huggingface.co/google/t5-efficient-tiny) and [Google T5 Efficient Small](https://huggingface.co/google/t5-efficient-small). Their upstream model cards specify the Apache License, Version 2.0. SQAIR changes the decoder configuration and adds visual conditioning, geometry inputs and learned fact heads. The released journal weights were trained for this project.

## Object detector

The selected detector originates from [PekingU RT DETR V2 R18](https://huggingface.co/PekingU/rtdetr_v2_r18vd). Its model card specifies the Apache License, Version 2.0. The detector selection report records the checkpoints considered by this project.

## Visual features

The visual encoder is [Google MobileNet V2](https://huggingface.co/google/mobilenet_v2_1.0_224). Its Hugging Face model card lists its license as other and links the original TensorFlow Models release. Refer to that upstream model card and original release for applicable terms. The visual encoder remains frozen in SQAIR. The traffic light color head is trained separately for this project.

## Dataset and literature

DTLD remains subject to the provider's terms described in [DATASET.md](DATASET.md). The reference paper retained under `lit` keeps its original authorship and copyright. The project does not grant a new license to third party data or literature.

A copy of the Apache License, Version 2.0, is included under `licenses` for the upstream components that specify it. This notice does not assign a new license to the original SQAIR code.
