
from src.dataset.ubfc_loader import UBFCDataLoader


DATASET_PATH = r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"


def main():
    print("\n========== UBFC-rPPG DATASET TEST ==========\n")

    loader = UBFCDataLoader(DATASET_PATH)

    folders = loader.get_recording_folders()
    print(f"Recording folders found: {len(folders)}")

    for folder in folders:
        print(f"\nTesting: {folder.name}")

        recording = loader.load_recording(folder)

        gt = recording["ground_truth"]
        video = recording["video"]

        print(f"Reference samples: {len(gt['timestamps'])}")
        print(f"Video FPS: {video['fps']:.2f}")
        print(f"Video frames: {video['frame_count']}")
        print(f"Video duration: {video['duration_seconds']:.2f} seconds")
        print(f"PPG samples: {len(gt['ppg_signal'])}")
        print("Status: SUCCESS")

    print("\n========== TEST COMPLETED ==========\n")


if __name__ == "__main__":
    main()
