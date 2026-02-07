import numpy as np
import sounddevice as sd
from scipy import signal

class DepthSonifier:
    def __init__(self, sample_rate=44100, sweep_duration=1.0, grid_size=(15, 20)):
        self.fs = sample_rate
        self.sweep_duration = sweep_duration
        self.grid_rows, self.grid_cols = grid_size
        
        # Audio settings
        self.base_freq = 220  # Base frequency (A3)
        self.max_freq = 880   # Max frequency for height-to-pitch mapping
        
        # Pre-calculate time array for a single column 'grain'
        self.grain_duration = self.sweep_duration / self.grid_cols
        self.t = np.linspace(0, self.grain_duration, int(self.fs * self.grain_duration), False)

    def _apply_low_pass(self, data, cutoff):
        """
        Applies a Butterworth low-pass filter using Second-Order Sections (sos).
        This is more stable and avoids Pylance unpacking errors.
        """
        nyq = 0.5 * self.fs
        # Ensure normal_cutoff is a float between 0 and 1
        normal_cutoff = float(np.clip(cutoff / nyq, 0.001, 0.999))
        
        # Use output='sos' (Second Order Sections) instead of 'ba'
        # This returns a single object (the filter coefficients)
        sos = signal.butter(2, normal_cutoff, btype='low', analog=False, output='sos')
        
        # Apply the filter using sosfilt
        return signal.sosfilt(sos, data)

    def _depth_to_amplitude(self, depth_val):
        # Inverse relationship: closer = exponentially louder
        # epsilon prevents extreme amplification at zero distance
        epsilon = 0.3  # Tunable: higher = more gentle, lower = more extreme
        return 1.0 / (depth_val + epsilon) 

    def _get_stereo_panning(self, col_index):
        pan = col_index / (self.grid_cols - 1)
        left_gain = np.sqrt(1.0 - pan)
        right_gain = np.sqrt(pan)
        return left_gain, right_gain

    def sonify_depth_map(self, depth_map, max_depth=5.0):
        h, w = depth_map.shape
        row_steps = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        col_steps = np.linspace(0, w, self.grid_cols + 1, dtype=int)
        
        full_audio_left = []
        full_audio_right = []

        for c in range(self.grid_cols):
            column_signal_l = np.zeros_like(self.t)
            column_signal_r = np.zeros_like(self.t)
            l_gain, r_gain = self._get_stereo_panning(c)

            for r in range(self.grid_rows):
                cell = depth_map[row_steps[r]:row_steps[r+1], col_steps[c]:col_steps[c+1]]
                if cell.size == 0: continue
                avg_depth = np.mean(cell)
                
                # 1. Height-to-Pitch Mapping
                freq = self.base_freq + (self.max_freq - self.base_freq) * (1 - (r / self.grid_rows))
                
                # 2. Height-to-Spectral-Color Mapping (The 'Vertical' fix)
                # Bottom rows (high r) = low cutoff (e.g. 400Hz)
                # Top rows (low r) = high cutoff (e.g. 8000Hz)
                cutoff = 400 + (8000 - 400) * (1 - (r / self.grid_rows))
                
                # 3. Generate a Sawtooth wave instead of Sine
                # Sawtooth has rich harmonics that the filter can 'color'
                tone = signal.sawtooth(2 * np.pi * freq * self.t)
                
                # 4. Apply the Spectral Coloring Filter
                tone = self._apply_low_pass(tone, cutoff)
                
                # 5. Apply Depth Amplitude
                amp = self._depth_to_amplitude(avg_depth)
                envelope = np.sin(np.pi * np.arange(len(self.t)) / len(self.t))
                tone = tone * amp * envelope
                
                column_signal_l += tone * l_gain
                column_signal_r += tone * r_gain

            full_audio_left.append(column_signal_l)
            full_audio_right.append(column_signal_r)

        audio_out_l = np.concatenate(full_audio_left)
        audio_out_r = np.concatenate(full_audio_right)
        stereo_signal = np.vstack((audio_out_l, audio_out_r)).T
        
        # No normalization - preserve metric amplitude relationship
        sd.play(stereo_signal, self.fs)