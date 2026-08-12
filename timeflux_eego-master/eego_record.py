import os
import pickle
import time
from datetime import datetime

import eego
import numpy as np


def _channel_name(channel):
    """Return the SDK channel label when it is exposed by the configuration."""
    if isinstance(channel, str):
        return channel.strip()

    for attribute in ("name", "label", "channel_name"):
        value = getattr(channel, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return str(channel).strip()


class EegoDriver:
    def __init__(
            self,
            sampling_rate=1000,
            reference_channels=None,
            reference_range=1,
            bipolar_channels=None,
            bipolar_range=4,
        amplifier_index=0,
        buffer_size=10000,
        connection_retries=10,
        retry_interval=1,
    ):
        self._dll_path = eego.sdk.default_dll()
        self._factory = None
        self._amplifier = None
        self._stream = None
        self.buffer_size = buffer_size

        for attempt in range(1, connection_retries + 1):
            try:
                self._factory = eego.glue.factory(self._dll_path, None)
                amplifiers = self._factory.amplifiers
                amplifier_count = len(amplifiers)
                if amplifier_count > 0:
                    print(f"Found {amplifier_count} amplifier(s): {amplifiers}")
                self._amplifier = amplifiers[amplifier_index]
            except IndexError:
                print(
                    f"Amplifier {amplifier_index} not found "
                    f"(attempt {attempt}/{connection_retries}), retrying..."
                )
                time.sleep(retry_interval)

            if self._amplifier:
                print("Connected to amplifier")
                break

        if not self._amplifier:
            print(f"EEGO SDK DLL: {self._dll_path}")
            print("Could not find EEG amplifier, is it connected and on?")
            raise ValueError(
                "Could not initialize EEG amplifier. The EEGO SDK did not "
                "enumerate any amplifier at the requested index."
            )

        self._ref_config = self._amplifier.get_default_config(
            "reference",
            names=reference_channels,
            signal_range=reference_range,
        )
        self._bip_config = self._amplifier.get_default_config(
            "bipolar",
            names=bipolar_channels,
            signal_range=bipolar_range,
        )
        self.reference_channel_names = [
            _channel_name(channel) for channel in self._ref_config.channels
        ]

        if sampling_rate not in self._amplifier.sampling_rates:
            raise ValueError(f"Unsupported sampling rate {sampling_rate} by {self._amplifier}")
        self._rate = sampling_rate

        print(f"Masks are {self._bip_config.mask} {self._ref_config.mask}")

        self._stream = self._amplifier.open_eeg_stream(
            self._rate,
            self._ref_config.range,
            self._bip_config.range,
            self._ref_config.mask,
            self._bip_config.mask,
        )

        self._start_timestamp = None
        self._reference_ts = None
        self._sample_count = None

        self.eeg_data = None
        self.bip_data = None
        self.eeg_data_buffer = None
        self.bip_data_buffer = None

        print(f"EEGO amplifier connected {self._amplifier}")

    def close(self):
        """Release the EEG stream when an online session ends."""
        stream, self._stream = self._stream, None
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    def get_data(self):
        """
        Read all currently available data from the EEGO stream.

        Returns:
            (eeg_data, bip_data)

        Shapes:
            eeg_data: (new_samples, reference_channels + 2)
            bip_data: (new_samples, bipolar_channels + 2)
        """
        if self._sample_count is None:
            buffer = self._stream.get_data()
            n_samples, _ = buffer.shape
            print(
                f"Dropped a total of {n_samples} samples of data between "
                "driver initialization and first node update"
            )
            self._sample_count = 0

        try:
            buffer = self._stream.get_data()
        except RuntimeError as ex:
            print(f"Eego SDK gave runtime error ({ex}), resuming the driver acquisition...")
            return None, None

        n_samples, n_channels = buffer.shape
        if n_samples <= 0:
            return None, None

        data = np.fromiter(buffer, dtype=np.float64).reshape(-1, n_channels)
        del buffer

        if self._sample_count == 0 and n_samples > 0:
            self._start_timestamp = (
                    np.datetime64(int(time.time() * 1e6), "us")
                    - int(1e6 * n_samples / self._rate)
            )
            self._reference_ts = self._start_timestamp

        self._sample_count += n_samples

        timestamps = (
                self._start_timestamp
                + (np.arange(n_samples + 1) * 1e6 / self._rate).astype("timedelta64[us]")
        )
        self._start_timestamp = timestamps[-1]

        eeg_col_idx = np.r_[np.arange(len(self._ref_config.channels)), [-2, -1]]
        self.eeg_data = data[:, eeg_col_idx]

        bip_col_idx = np.r_[
            np.arange(len(self._bip_config.channels)) + len(self._ref_config.channels),
            [-2, -1],
        ]
        self.bip_data = data[:, bip_col_idx]

        if self.eeg_data_buffer is None:
            self.eeg_data_buffer = self.eeg_data
        else:
            self.eeg_data_buffer = np.concatenate((self.eeg_data_buffer, self.eeg_data), axis=0)
            self.eeg_data_buffer = self.eeg_data_buffer[-self.buffer_size:, :]

        if self.bip_data_buffer is None:
            self.bip_data_buffer = self.bip_data
        else:
            self.bip_data_buffer = np.concatenate((self.bip_data_buffer, self.bip_data), axis=0)
            self.bip_data_buffer = self.bip_data_buffer[-self.buffer_size:, :]

        return self.eeg_data, self.bip_data

    def get_data_of_size(self, size):
        """
        Update the internal buffer and return the latest size samples.
        """
        self.get_data()
        if size > self.buffer_size:
            raise ValueError(f"Requested size {size} exceeds buffer_size {self.buffer_size}")
        if self.eeg_data_buffer is None:
            return None, None

        current_len = self.eeg_data_buffer.shape[0]
        if current_len < size:
            size = current_len

        return self.eeg_data_buffer[-size:, :], self.bip_data_buffer[-size:, :]


class EegoImpedanceReader:
    """Read reference-channel impedances from an eego impedance stream."""

    def __init__(
        self,
        reference_channels=None,
        amplifier_index=0,
        connection_retries=10,
        retry_interval=1,
    ):
        self._dll_path = eego.sdk.default_dll()
        self._factory = None
        self._amplifier = None
        self._stream = None

        for attempt in range(1, connection_retries + 1):
            try:
                self._factory = eego.glue.factory(self._dll_path, None)
                amplifiers = self._factory.amplifiers
                amplifier_count = len(amplifiers)
                if amplifier_count > 0:
                    print(f"Found {amplifier_count} amplifier(s): {amplifiers}")
                self._amplifier = amplifiers[amplifier_index]
            except IndexError:
                print(
                    f"Amplifier {amplifier_index} not found "
                    f"(attempt {attempt}/{connection_retries}), retrying..."
                )
                time.sleep(retry_interval)

            if self._amplifier:
                print("Connected to amplifier for impedance check")
                break

        if not self._amplifier:
            print(f"EEGO SDK DLL: {self._dll_path}")
            print("Could not find EEG amplifier, is it connected and on?")
            raise ValueError(
                "Could not initialize EEG amplifier for impedance check. "
                "The EEGO SDK did not enumerate any amplifier at the requested index."
            )

        self._ref_config = self._amplifier.get_default_config(
            "reference",
            names=reference_channels,
        )
        self.reference_channel_names = [
            _channel_name(channel) for channel in self._ref_config.channels
        ]
        print(f"Impedance mask is {self._ref_config.mask}")
        self._stream = self._amplifier.open_impedance_stream(self._ref_config.mask)

    def close(self):
        stream, self._stream = self._stream, None
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    def get_data(self):
        if self._stream is None:
            return None
        buffer = self._stream.get_data()
        n_samples, n_channels = buffer.shape
        if n_samples <= 0:
            return None
        data = np.fromiter(buffer, dtype=np.float64).reshape(-1, n_channels)
        del buffer
        return data


def record_eego_data(
        duration_seconds,
        output_dir="./save_dir",
        subject_name="subject",
        sampling_rate=1000,
        amplifier_index=0,
        reference_channels=None,
        reference_range=1,
        bipolar_channels=None,
        bipolar_range=4,
        drop_reference_channel=31,
        save_bipolar=True,
):
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0")

    target_samples = int(duration_seconds * sampling_rate)
    driver = EegoDriver(
        sampling_rate=sampling_rate,
        reference_channels=reference_channels,
        reference_range=reference_range,
        bipolar_channels=bipolar_channels,
        bipolar_range=bipolar_range,
        amplifier_index=amplifier_index,
        buffer_size=max(target_samples + sampling_rate, sampling_rate * 10),
    )

    eeg_chunks = []
    bip_chunks = []
    collected_samples = 0

    while collected_samples < target_samples:
        eeg_data, bip_data = driver.get_data()
        if eeg_data is None or eeg_data.shape[0] == 0:
            time.sleep(0.01)
            continue

        eeg_chunks.append(eeg_data)
        if save_bipolar and bip_data is not None:
            bip_chunks.append(bip_data)
        collected_samples += eeg_data.shape[0]
        time.sleep(0.01)

    eeg = np.concatenate(eeg_chunks, axis=0)[:target_samples, :].T

    if drop_reference_channel is not None and 0 <= drop_reference_channel < eeg.shape[0]:
        eeg = np.delete(eeg, drop_reference_channel, axis=0)

    save_data = {
        "data": eeg * 1e6,
        "sampling_rate": sampling_rate,
        "duration_seconds": duration_seconds,
        "subject_name": subject_name,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "amplifier_index": amplifier_index,
        "unit": "microvolt",
        "source": "EEGO",
    }

    if save_bipolar and bip_chunks:
        bip = np.concatenate(bip_chunks, axis=0)[:target_samples, :].T
        save_data["bipolar_data"] = bip * 1e6

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(output_dir, f"{timestamp}_{subject_name}_eego.pkl")
    with open(file_path, "wb") as file:
        pickle.dump(save_data, file)

    return file_path


if __name__ == "__main__":
    saved_path = record_eego_data(
        duration_seconds=10,
        output_dir="./save_dir",
        subject_name="test",
    )
    print(f"Saved EEGO data to {saved_path}")
