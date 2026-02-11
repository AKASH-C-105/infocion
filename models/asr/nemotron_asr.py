import torch
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf
from typing import List
import soundfile as sf
import numpy as np
import tempfile
import os

class NemotronASR:
    """Speech-to-text using Nemotron Speech Streaming model."""
    
    def __init__(self, model_name: str = "nvidia/nemotron-speech-streaming-en-0.6b"):
        print(f"Loading ASR model: {model_name}...")
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)
        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        
        self._disable_cuda_graphs()
        print("✅ ASR model loaded!")
    
    def _disable_cuda_graphs(self):
        """Disable CUDA graphs in the decoding pipeline."""
        try:
            if hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'decoding'):
                decoder = self.model.decoding.decoding
                if hasattr(decoder, 'decoding_computer') and decoder.decoding_computer is not None:
                    decoder.decoding_computer.cuda_graphs_mode = None
                    print("  → Disabled CUDA graphs on decoding_computer")
                    return
        except Exception as e:
            print(f"  → Direct patch failed: {e}")
        
        try:
            if hasattr(self.model, 'cfg') and hasattr(self.model.cfg, 'decoding'):
                decoding_cfg = OmegaConf.to_container(self.model.cfg.decoding, resolve=True)
                decoding_cfg = OmegaConf.create(decoding_cfg)
                OmegaConf.set_struct(decoding_cfg, False)
                
                if 'greedy' in decoding_cfg and decoding_cfg.greedy is not None:
                    decoding_cfg.greedy.cuda_graphs_mode = None
                
                self.model.change_decoding_strategy(decoding_cfg)
                
                if hasattr(self.model.decoding, 'decoding'):
                    decoder = self.model.decoding.decoding
                    if hasattr(decoder, 'decoding_computer') and decoder.decoding_computer is not None:
                        decoder.decoding_computer.cuda_graphs_mode = None
                
                print("  → Rebuilt decoding strategy with CUDA graphs disabled")
        except Exception as e:
            print(f"  → Config rebuild failed: {e}")
    
    def _to_mono(self, audio_path: str) -> str:
        """Convert audio to mono if needed, return path to mono file."""
        audio, sr = sf.read(audio_path)
        
        # Already mono
        if len(audio.shape) == 1 or audio.shape[1] == 1:
            return audio_path
        
        # Convert to mono by averaging channels
        audio_mono = np.mean(audio, axis=1)
        
        # Write to temp file
        temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        sf.write(temp_file.name, audio_mono, sr)
        return temp_file.name
    
    def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file to text."""
        mono_path = self._to_mono(audio_path)
        try:
            transcriptions = self.model.transcribe([mono_path])
            return transcriptions[0] if transcriptions else ""
        finally:
            # Clean up temp file if we created one
            if mono_path != audio_path:
                os.unlink(mono_path)
    
    def transcribe_batch(self, audio_paths: List[str]) -> List[str]:
        """Transcribe multiple audio files."""
        mono_paths = [self._to_mono(p) for p in audio_paths]
        try:
            return self.model.transcribe(mono_paths)
        finally:
            for mono_path, orig_path in zip(mono_paths, audio_paths):
                if mono_path != orig_path:
                    os.unlink(mono_path)

asr_model = NemotronASR()
print("ASR loaded")