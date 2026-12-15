# Data, licences and acknowledgements

## Data and licences

Training data comes from the [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay)
dataset on Hugging Face, which has no licence. It is not in this repository or its releases;
`scripts/build_data.sh` downloads it and rebuilds everything derived from it on your machine.
Keep it private. Our recordings of live matches are not shipped either, apart from the masked
clips in the `live-games` release, because they show other players. Live results were scored with the official Clash Royale API. Clash Royale is a
trademark of Supercell; this project is not affiliated with or endorsed by Supercell.

## Acknowledgements

- [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) by itzik123: the simulator engine,
  the base PPO trainer and the live loop we build on (licence in `engine/LICENSE`). Our changes
  are commits on the fork [sjdoane/ClashRoyaleAi](https://github.com/sjdoane/ClashRoyaleAi).
- [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) by VanguardX101: the human
  replays used for imitation learning and as replay opponents.
- [KataCR](https://github.com/wty-yy/KataCR) by wty-yy: detector baseline, arena crop and part
  of the detector's training frames.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics): the unit detector.
