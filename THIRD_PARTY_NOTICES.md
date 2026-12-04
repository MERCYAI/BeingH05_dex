# Third-party sources and licenses

This repository contains code snapshots used for DexJoCo experiments. Pretrained weights, training data, and simulation mesh assets are downloaded separately.

| Source | Pinned revision | Use and license |
|---|---|---|
| [Being-H](https://github.com/BeingBeyond/Being-H) | `27ec67b84ac6c8e55f95408205e1ad7ba8bec253` | Being-H0.5 model and training tools; Apache-2.0, see `licenses/Being-H-APACHE-2.0.txt` |
| [DexJoCo](https://github.com/brave-eai/dexjoco) | `8d23b0fab23b17a58c4b55f3942e17013aaf8267` | Simulator, task configurations, and evaluation client; MIT, see `licenses/DexJoCo-MIT.txt` |
| [Being-H05-2B](https://huggingface.co/BeingBeyond/Being-H05-2B) | `bb31ffcf7d67a8d5ec82d715d5e1678581ef6374` | Official initialization weights; downloaded separately under the model's license |
| [DexJoCo LeRobot data](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot) | `5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3` | All 11 `rand_obj` tasks; downloaded separately under the dataset's license |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) | `f34104cf6ebefacd7b7e07955ee7aaa823e616ac` | The installer downloads the official source and installs rotation transforms without compiled extensions; its license is retained in the download directory |

`baseline/vendor/Being-H05` and `experiments/hand_expert/vendor/Being-H05` are experimental snapshots derived from the Being-H revision above. They include compatibility and runtime changes and are not unmodified upstream checkouts. Separate snapshots keep baseline and expert training changes isolated.

Project additions include data adapters, training entry points, the multiscale temporal adapter, hand expert, geometry supervision, and evaluation utilities. The evaluation client extends DexJoCo code; the repository's top-level license does not replace upstream licenses.

The multiscale action adapter draws on the temporal modeling ideas of [ActionUNet](https://github.com/Di-Zhu123/ActionUNet). It is implemented between the Being-H0.5 action expert and its original action decoder. This project does not port the full ActionUNet method or claim to reproduce its paper results.
