import torch
import torchaudio


class LavaSRModelLoader:
    """Loads a LavaSR model for audio enhancement.

    Uses LavaEnhance2 (v2 enhancer weights) from a Hugging Face repo or local path.
    The loaded model is passed to the enhance nodes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": ("STRING", {"default": "YatharthS/LavaSR"}),
                "device": (["auto", "cuda", "cpu", "mps"],),
            }
        }

    RETURN_TYPES = ("LAVASR_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "audio/LavaSR"

    def load_model(self, model_name, device):
        from LavaSR.model import LavaEnhance2

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        model = LavaEnhance2(model_name, device)
        return (model,)


class LavaSREnhance:
    """Enhances a ComfyUI AUDIO tensor using LavaSR.

    Accepts any sample rate and channel count. Audio is downmixed to mono
    and resampled to 16 kHz before processing. Output is 48 kHz mono.

    The LR (Linkwitz-Riley) merger cutoff controls the crossover frequency
    used when blending the original low-frequency content with the enhanced
    high-frequency content. Set it roughly to half the input sample rate.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LAVASR_MODEL",),
                "audio": ("AUDIO",),
                "denoise": ("BOOLEAN", {"default": True}),
                "batch_mode": ("BOOLEAN", {"default": False}),
                "lr_cutoff_hz": (
                    "INT",
                    {"default": 8000, "min": 1000, "max": 24000, "step": 100},
                ),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "enhance_audio"
    CATEGORY = "audio/LavaSR"

    def enhance_audio(self, model, audio, denoise, batch_mode, lr_cutoff_hz):
        from LavaSR.enhancer.linkwitz_merge import FastLRMerge

        waveform = audio["waveform"]  # [B, C, T]
        sample_rate = audio["sample_rate"]

        # Configure the LR refiner on the BWE model
        model.bwe_model.lr_refiner = FastLRMerge(
            device=model.device,
            cutoff=lr_cutoff_hz,
            transition_bins=1024,
        )

        results = []
        for i in range(waveform.shape[0]):
            wav = waveform[i]  # [C, T]

            # Downmix to mono [1, T]
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)

            # Resample to 16 kHz (expected input rate for LavaSR)
            if sample_rate != 16000:
                wav = torchaudio.functional.resample(wav, sample_rate, 16000)

            wav = wav.to(model.device)

            # enhance() expects [1, T] at 16 kHz and returns a 1-D tensor at 48 kHz
            enhanced = model.enhance(wav, enhance=True, denoise=denoise, batch=batch_mode)
            enhanced = enhanced.cpu().reshape(1, -1)  # [1, T]
            results.append(enhanced)

        # Pad to equal length and stack to [B, 1, T]
        max_len = max(r.shape[-1] for r in results)
        padded = [
            torch.nn.functional.pad(r, (0, max_len - r.shape[-1]))
            for r in results
        ]
        output_waveform = torch.stack(padded, dim=0)

        return ({"waveform": output_waveform, "sample_rate": 48000},)


class LavaSREnhanceFile:
    """Loads an audio file and enhances it using LavaSR.

    This node uses the model's built-in load_audio() method, which configures
    the LR merger cutoff automatically. Set cutoff_hz to 0 to use the default
    (half the input sample rate).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LAVASR_MODEL",),
                "audio_file": ("STRING", {"default": "input.wav"}),
                "denoise": ("BOOLEAN", {"default": True}),
                "batch_mode": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "input_sr": (
                    "INT",
                    {"default": 16000, "min": 8000, "max": 48000, "step": 100},
                ),
                "cutoff_hz": (
                    "INT",
                    {"default": 0, "min": 0, "max": 24000, "step": 100},
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "enhance_file"
    CATEGORY = "audio/LavaSR"

    def enhance_file(
        self, model, audio_file, denoise, batch_mode, input_sr=16000, cutoff_hz=0
    ):
        cutoff_arg = cutoff_hz if cutoff_hz > 0 else None
        wav, sr = model.load_audio(audio_file, input_sr=input_sr, cutoff=cutoff_arg)

        # enhance() returns a 1-D tensor at 48 kHz
        enhanced = model.enhance(wav, enhance=True, denoise=denoise, batch=batch_mode)
        enhanced = enhanced.cpu().reshape(1, -1)  # [1, T]

        # Shape for ComfyUI AUDIO: [B, C, T]
        output_waveform = enhanced.unsqueeze(0)  # [1, 1, T]

        return ({"waveform": output_waveform, "sample_rate": 48000},)


NODE_CLASS_MAPPINGS = {
    "LavaSRModelLoader": LavaSRModelLoader,
    "LavaSREnhance": LavaSREnhance,
    "LavaSREnhanceFile": LavaSREnhanceFile,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LavaSRModelLoader": "LavaSR Model Loader",
    "LavaSREnhance": "LavaSR Enhance Audio",
    "LavaSREnhanceFile": "LavaSR Enhance Audio File",
}
