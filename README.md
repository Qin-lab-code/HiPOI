# HiPOI: Hierarchical Intention Modeling for Next POI Recommendation

This repository provides the official PyTorch implementation of **"HiPOI: Hierarchical Intention Modeling for Next POI Recommendation"**, accepted to the Main Technical Track of **AAAI-27**.

HiPOI uses a large language model to infer coarse intentions from POI semantics and spatiotemporal context. It then uses a residual quantization variational autoencoder (RQVAE) to encode multimodal POI features as discrete semantic IDs and refine each intention into sub-intentions. A spatiotemporal Transformer learns representations from the resulting four-level tree (trajectory, intention, sub-intention, POI). A spatial influence graph adjusts the predictions to account for geographic feasibility.

## Architecture

HiPOI combines **hierarchical semantic extraction**, **fine-grained POI intention modeling**, **spatiotemporal tree-guided representation learning**, and **prediction with spatial calibration**.

![Overview of the HiPOI architecture](architecture.png)

## Requirements

```text
python==3.12
torch==2.5.0
numpy==2.1.2
```

## Data Preparation

We use Foursquare check-ins from Phoenix (PHO), Singapore (SIN), and New York City (NYC). For each city, we adapt the trajectory segmentation and chronological split used in [GETNext](https://arxiv.org/abs/2303.04741) (steps 2 and 3).

1. Collect POI reviews, images, and descriptions from Foursquare City Guide. Filter out users and POIs with fewer than 10 interactions.
2. Sort each user's check-ins by time, split trajectories at 24-hour gaps, and discard single-visit trajectories.
3. Split trajectories chronologically into training, validation, and test sets (8:1:1). Hold out the last visit of each trajectory as the prediction target.
4. Use an LLM to summarize each POI's characteristics and potential visit purposes from its available content. Given these summaries, visit times, and distances between consecutive POIs, prompt the LLM to group the observed visits into coarse intentions.
5. Generate image captions and encode reviews, captions, and original POI descriptions separately for each POI.

## Training and Evaluation

Training uses trajectories with at least two check-ins. Validation and testing require at least three. The last check-in is the target.

```bash
python train.py --city PHO --checkpoint runs/hipoi.pt
python evaluate.py --checkpoint runs/hipoi.pt --split val
python evaluate.py --checkpoint runs/hipoi.pt --split test
```
