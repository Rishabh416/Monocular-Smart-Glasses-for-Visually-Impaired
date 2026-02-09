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

        # Envelope settings for smoother transitions
        self.fade_in_ms = 50   # Fade in time in milliseconds
        self.fade_out_ms = 150  # Fade out time in milliseconds

    def _apply_envelope(self, data, total_samples):
        """Apply smooth fade-in and fade-out envelope to reduce clicks."""
        fade_in_samples = int(self.fs * self.fade_in_ms / 1000)
        fade_out_samples = int(self.fs * self.fade_out_ms / 1000)

        envelope = np.ones(total_samples)

        # Smooth fade-in using cosine curve
        if fade_in_samples > 0:
            fade_in_curve = 0.5 * (1 - np.cos(np.pi * np.arange(fade_in_samples) / fade_in_samples))
            envelope[:fade_in_samples] = fade_in_curve

        # Smooth fade-out using cosine curve
        if fade_out_samples > 0:
            fade_out_curve = 0.5 * (1 + np.cos(np.pi * np.arange(fade_out_samples) / fade_out_samples))
            envelope[-fade_out_samples:] = fade_out_curve

        return data * envelope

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

    def sonify_depth_map(self, depth_map):
        h, w = depth_map.shape
        row_steps = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        col_steps = np.linspace(0, w, self.grid_cols + 1, dtype=int)

        # Create one continuous sweep duration instead of discrete grains
        total_samples = int(self.fs * self.sweep_duration)
        t_continuous = np.linspace(0, self.sweep_duration, total_samples, False)

        audio_out_l = np.zeros(total_samples)
        audio_out_r = np.zeros(total_samples)

        # For each column, determine its time window across the continuous signal
        for c in range(self.grid_cols):
            col_start_sample = int((c / self.grid_cols) * total_samples)
            col_end_sample = int(((c + 1) / self.grid_cols) * total_samples)
            col_samples = col_end_sample - col_start_sample

            if col_samples == 0:
                continue

            # Get stereo panning for this column
            l_gain, r_gain = self._get_stereo_panning(c)

            # Create time array for this column's portion
            t_col = t_continuous[col_start_sample:col_end_sample]

            # Mix all vertical frequencies at this horizontal position
            column_signal_l = np.zeros(col_samples)
            column_signal_r = np.zeros(col_samples)

            for r in range(self.grid_rows):
                cell = depth_map[row_steps[r]:row_steps[r+1], col_steps[c]:col_steps[c+1]]
                if cell.size == 0:
                    continue
                avg_depth = np.mean(cell)

                # 1. Height-to-Pitch Mapping
                freq = self.base_freq + (self.max_freq - self.base_freq) * (1 - (r / self.grid_rows))

                # 2. Height-to-Spectral-Color Mapping
                cutoff = 400 + (8000 - 400) * (1 - (r / self.grid_rows))

                # 3. Generate a Sine wave (smooth and natural sounding)
                tone = np.sin(2 * np.pi * freq * t_col)

                # 4. Apply the Spectral Coloring Filter
                tone = self._apply_low_pass(tone, cutoff)

                # 5. Apply Depth Amplitude
                amp = self._depth_to_amplitude(avg_depth)
                tone = tone * amp

                column_signal_l += tone * l_gain
                column_signal_r += tone * r_gain

            audio_out_l[col_start_sample:col_end_sample] = column_signal_l
            audio_out_r[col_start_sample:col_end_sample] = column_signal_r

        stereo_signal = np.vstack((audio_out_l, audio_out_r)).T

        # Apply overall envelope for smoother start/end
        fade_in_samples = int(self.fs * self.fade_in_ms / 1000)
        fade_out_samples = int(self.fs * self.fade_out_ms / 1000)
        envelope = np.ones(total_samples)

        if fade_in_samples > 0:
            fade_in_curve = 0.5 * (1 - np.cos(np.pi * np.arange(fade_in_samples) / fade_in_samples))
            envelope[:fade_in_samples] = fade_in_curve

        if fade_out_samples > 0:
            fade_out_curve = 0.5 * (1 + np.cos(np.pi * np.arange(fade_out_samples) / fade_out_samples))
            envelope[-fade_out_samples:] = fade_out_curve

        stereo_signal = stereo_signal * envelope[:, np.newaxis]

        # Reduce gain to prevent clipping when frequencies mix together
        max_val = np.max(np.abs(stereo_signal))
        if max_val > 0.9:
            stereo_signal = stereo_signal * (0.9 / max_val)

        # No normalization - preserve metric amplitude relationship
        sd.play(stereo_signal, self.fs)