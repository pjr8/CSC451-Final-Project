# Streamlit demo and Cloud Run

Use the public URL in the [project README](README.md) for the live demo. Open the bundled validation example to generate a 24-hour forecast, show its historical error band, and download the forecast CSV. A custom file uses the same two columns as [`demo_input.csv`](results/final/demo_input.csv), with 336 consecutive UTC hours and Celsius values.

## Local Docker fallback

The submission bundle includes the representative seed 11 weights. After cloning GitHub, download `sequence_checkpoint.pt` from the [final release](https://github.com/pjr8/CSC451-Final-Project/releases/tag/final-2026-12-07) into `results/final/`. The app verifies the weight file against `results/final/checkpoint.sha256`. A normal Python launch can also download the weights automatically.

From the repository root:

```bash
docker build -t bradley-temperature-forecast .
docker run --rm -p 8080:8080 bradley-temperature-forecast
```

Open `http://localhost:8080`. The container uses the CPU PyTorch wheel, ships the checkpoint and sample with the app, reads the platform's `PORT` variable, and runs as an unprivileged user. The Docker build context includes runtime files only.

## Cloud Run deployment

With a billed Google Cloud project, enable Cloud Run and Artifact Registry. Create a Docker-format repository, configure Docker authentication for its host, and replace `PROJECT`, `REGION`, and `REPOSITORY` below. The deployed revision runs on CPU and has a service limit of one active instance with a minimum of zero.

```bash
IMAGE="REGION-docker.pkg.dev/PROJECT/REPOSITORY/bradley-temperature-forecast:v1"
docker tag bradley-temperature-forecast "$IMAGE"
docker push "$IMAGE"
gcloud run deploy bradley-temperature-forecast --image "$IMAGE" \
  --project PROJECT --region REGION --port 8080 --cpu 1 --memory 1Gi \
  --min 0 --max 1 --concurrency 8 --timeout 600 --cpu-throttling \
  --allow-unauthenticated
```

Visit the service URL and run the bundled example from a private browser session. `/_stcore/health` checks service startup. Browser interaction also checks that the Streamlit session and the model finish a forecast. Keep the service available through grading week.

## Rebuild the charts

```bash
python -m pip install -r requirements-figures.txt
python final_figures.py
```

The figures read the saved final evaluation outputs. This step leaves the trained model and held-out evaluation alone.
