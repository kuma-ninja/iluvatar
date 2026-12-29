<p align="center">
  <img src="assets/banner.png" alt="Iluvatar: with each note, Eru crafts worlds" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/iluvatar/"><img alt="PyPI" src="https://img.shields.io/pypi/v/iluvatar?color=8b5cf6"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2dd4bf">
  <img alt="Status: prototype" src="https://img.shields.io/badge/status-prototype-f59e0b">
  <img alt="Python" src="https://img.shields.io/badge/python-3.x-3b82f6">
</p>

# Iluvatar

> *With each note, Eru crafts worlds, blending music and magic into stunning realities.*

Iluvatar turns **the emotion carried by a song** into **parameters for procedural worlds**.
Give it an artist and a song name: it fetches the audio, extracts musical features, classifies the
emotion, and outputs a noise configuration that a game engine can use to shape a map in real time.

<p align="center">
  <img src="assets/emotion-worlds.gif" alt="Terrain changing with the emotion of the music: ice peaks, plains and beaches, volcanic ridges, misty hills" width="720">
</p>

## How it works

<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline: music, audio features, emotion classifier and noise parameters, Godot noise JSON" width="100%">
</p>

1. **Music**: `MusicDownloader` searches YouTube for `artist + song` and downloads the audio (`yt-dlp`).
2. **Audio features**: `Iluvatar.extract_features` uses [librosa](https://librosa.org) to build a
   155-value vector: 13 MFCCs, 12 chroma bins, 128 mel-spectrogram bands, tempo and zero-crossing rate.
3. **Emotion classifier**: a small PyTorch MLP (155 → 128 → 64 → 6) labels the song as one of
   `sadness`, `happiness`, `fear`, `anger`, `surprise` or `disgust`.
4. **Noise parameters**: `Iluvatar.process_input` maps the features to four values and
   `format_to_godot_noise` shapes them as a noise configuration (type, frequency, fractal type, octaves).

> **Prototype.** The classifier and the feature-to-noise mapping are first versions. The
> [roadmap](#roadmap) describes where they are going.

## Quick start

```bash
git clone https://github.com/kuma-ninja/iluvatar.git
cd iluvatar
pip install -r requirements.txt     # or: conda install --file requirements.txt
```

`requirements.txt` covers the CLI. The API and the classifier also need `torch`, `fastapi`,
`uvicorn`, `elasticsearch` and `mlflow`.

Create your configuration (the file is not committed):

```bash
cp config.env.example config.env
# OUTPUT_PATH  -> folder where downloaded audio is stored
# YOUTUBE_TOKEN -> your YouTube Data API v3 key
```

### Command line

```bash
python main.py "<artist>" "<song name>"
```

The result is written to `noise_meshe.json`.

### As a library

```python
from iluvatar import Iluvatar, MusicDownloader

md = MusicDownloader(YOUTUBE_TOKEN, OUTPUT_PATH)
path = md.download_music("<artist>", "<song name>")

features = Iluvatar.extract_features(path)          # 155 values
params = Iluvatar.process_input(features)           # 4 values
noise = Iluvatar.format_to_godot_noise(params)      # noise configuration
```

### Output

An example of the generated configuration (values depend on the song):

```json
{
    "noise_type": 3,
    "frequency": 0.4132,
    "fractal": {
        "type": 1,
        "octaves": 5
    }
}
```

## Data and experiments so far

| Track | Data | Status |
| :---- | :--- | :----- |
| Instrumental model | About 200 manually labelled songs (six emotion labels) combined with [GTZAN](https://www.kaggle.com/datasets/carlthome/gtzan-genre-collection) (1000 clips, 10 genres) | First version: one neural network on 155 audio features. A genre-classification experiment reached 71.5% accuracy. |
| Lyrics model | [Song information and lyrics](https://www.kaggle.com/datasets/suraj520/music-dataset-song-information-and-lyrics) (660 songs) plus lyrics collected from [Genius](https://genius.com/) | First version in an NLP notebook |
| Noise converter | Audio features to noise type, frequency, fractal type and octaves (Perlin-style, Godot format) | Working. A v2 with 167 input features is in design. |
| Transform model | Geometry extracted locally from a personal copy of Risk of Rain 2 (Unity to Godot with [unitypackage_godot and unidot importer](https://gamefromscratch.com/move-from-unity-to-godot-engine-in-seconds/)) | Exploring. The first extraction script reached 26% accuracy and produced broken meshes. |

The target of the transform model is a JSON mesh with N points in three dimensions, where each point depends on the previous one.
Hopoo Games / Gearbox Publishing, *Risk of Rain 2*, is used strictly as local geometric reference data for terrain topology experiments. No game assets are distributed in this repository.
Experiments are tracked with MLflow. The notebooks for feature extraction, music download and the lyrics model are being prepared for a `notebooks/` folder.

### References

- Tzanetakis and Cook, *Musical genre classification of audio signals* (GTZAN).
- Sebastian Lague, [Godot Marching Cubes](https://github.com/SebLague/Godot-Marching-Cubes).
- Sudhakaran et al., *Growing 3D Artefacts and Functional Machines with Neural Cellular Automata* ([Minecraft Morphogenesis](https://www.youtube.com/watch?v=-EzztzKoPeo)).

## API

The API stores each analysed song in Elasticsearch, so a song is only processed once.

```bash
docker compose up -d                 # Elasticsearch + Kibana (see docker-compose.yml)
uvicorn app:app --port 8080
```

| Method | Route | Description |
| :----- | :---- | :---------- |
| `GET`  | `/` | Health check |
| `GET`  | `/musics/{id}` | Get a stored song by id |
| `GET`  | `/musics/?music=<name>&artist=<artist>` | Search stored songs |
| `POST` | `/musics/` | Analyse a song. Body: `{"artist": "...", "music": "..."}` |

`POST /musics/` returns the song's features, the emotion `label` and the noise configuration
(`simple_noise`).

## Roadmap

Three models are planned. Boxes mark what has a first version.

- [x] **Instrumental classifier**: melody, harmony and rhythm to an emotion
- [x] **Lyrics classifier**: lyrics and comments to the main emotion of the song (first version, notebook)
- [ ] **Transform model** (regression): music properties and the previous models' outputs to a game-matrix JSON

They are delivered in four stages:

1. **MVP: procedural map for games.** Drafts and notebooks with 1 to 2 datasets and 1 model.
   - [x] Noise parameters generated from a song
   - [x] REST API and Elasticsearch storage
2. **Validating and feedback.** GitHub and observability: 4 datasets, 2 models and noises.
   - [x] Open repository, PyPI package and Docker Compose
   - [ ] Notebooks and trained weights published in the repository
3. **Iteration and continuous improvement.** Container and retrain: delivery integrations and marching cubes.
4. **Scaling and sustainment.** Completion, sharing and restart.

Looking further ahead: `gdTree3d`, materials, solid objects, art style and model refinement, and a community around the project.

## Contributing

Ideas, issues and pull requests are welcome, especially around datasets for music emotion,
lyrics models and engine integrations.

## License

[MIT](LICENSE)
