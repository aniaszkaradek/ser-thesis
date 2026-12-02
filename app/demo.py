import argparse
import time
from pathlib import Path

import gradio as gr
import librosa
import librosa.display
import numpy as np
from matplotlib.figure import Figure

from src.config import FMAX, FMIN, HOP_LENGTH, LABELS_PL, MODELS_DIR, N_FFT, N_MELS, SAMPLE_RATE
from src.data.preprocess import preprocess_file
from src.models.predictor import EmotionPredictor, SklearnPredictor, TorchPredictor

def make_plot(audio_path: str) -> Figure:
    y = preprocess_file(Path(audio_path))
    fig = Figure(figsize=(8, 5))
    ax_wave, ax_mel = fig.subplots(2, 1)

    librosa.display.waveshow(y, sr=SAMPLE_RATE, ax=ax_wave, color="#4c72b0")
    ax_wave.set_title("Przebieg czasowy")
    ax_wave.set_xlabel("Czas [s]")

    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, fmin=FMIN, fmax=FMAX
    )
    img = librosa.display.specshow(
        librosa.power_to_db(mel, ref=np.max), sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
        x_axis="time", y_axis="mel", fmin=FMIN, fmax=FMAX, ax=ax_mel,
    )
    ax_mel.set_title("Mel-spektrogram [dB]")
    ax_mel.set_xlabel("Czas [s]")
    fig.colorbar(img, ax=ax_mel, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def build_demo(predictors: dict[str, EmotionPredictor]) -> gr.Blocks:
    def recognize(audio_path: str | None, model_name: str):
        if audio_path is None:
            raise gr.Error("Add the audio.")
        try:
            start = time.perf_counter()
            probs = predictors[model_name].predict(Path(audio_path))
            elapsed_ms = (time.perf_counter() - start) * 1000
            figure = make_plot(audio_path)
        except ValueError as error:      # too short / silent, raised by the predictor
            raise gr.Error(str(error))
        except Exception:                # unreadable or unsupported file
            raise gr.Error("Nie udało się wczytać pliku. Użyj nagrania audio, np. WAV.")

        labels = {LABELS_PL[emotion]: p for emotion, p in probs.items()}
        best = max(labels, key=labels.get)
        filename = Path(audio_path).name
        return (labels, f"## Rozpoznana emocja: **{best}**\n\nModel: {model_name} · Plik: `{filename}`",
                figure, f"Czas rozpoznawania: {elapsed_ms:.0f} ms")

    with gr.Blocks(title="Rozpoznawanie emocji w mowie") as demo:
        gr.Markdown("# Rozpoznawanie emocji w mowie\nWgraj nagranie albo nagraj głos mikrofonem.\n\n"
                    "*Modele uczono na nagraniach aktorskich w języku angielskim. Dla innych języków "                    
                    "i nagrań z mikrofonu wyniki są mniej wiarygodne.*")

        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Nagranie")
                model_choice = gr.Dropdown(choices=list(predictors), value=list(predictors)[0],
                                           label="Model")
                button = gr.Button("Rozpoznaj emocję", variant="primary")
            with gr.Column():
                best_emotion = gr.Markdown()
                label = gr.Label(num_top_classes=6, label="Prawdopodobieństwa")
                timing = gr.Markdown()
        plot = gr.Plot(label="Podgląd nagrania")
        button.click(recognize, inputs=[audio, model_choice],
                     outputs=[label, best_emotion, plot, timing])
    return demo


#label in the dropdown -> (predictor class, model file); the first entry is the default
MODEL_FILES = {
    "CNN ze SpecAugment (RAVDESS + CREMA-D)": (TorchPredictor, "cnn_specaug_combined_s1.pt"),
    "SVM (231 cech, RAVDESS + CREMA-D)": (SklearnPredictor, "svm_baseline_combined.joblib"),
    "Random Forest (231 cech, RAVDESS + CREMA-D)": (SklearnPredictor, "rf_baseline_combined.joblib"),
    "CNN (mel-spektrogram, RAVDESS)": (TorchPredictor, "cnn_noaug.pt"),
    "SVM (231 cech, RAVDESS)": (SklearnPredictor, "svm_baseline.joblib"),
    "Random Forest (231 cech, RAVDESS)": (SklearnPredictor, "rf_baseline.joblib"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Speech emotion recognition demo")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()
    predictors = {}
    for name, (predictor_class, filename) in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if path.exists():
            predictors[name] = predictor_class.load(path)
        else:
            print(f"Pominięto model '{name}': brak pliku {path}")
    build_demo(predictors).launch(share=args.share)


if __name__ == "__main__":
    main()
