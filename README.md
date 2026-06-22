# Model Implementation Documentation

This document provides a detailed, line-by-line explanation of the `model.ipynb` notebook, which implements a YOLOv8 object detection model for detecting pedestrians, cars, and traffic signs in images.

---

## Table of Contents
1. [Cell 0: Setup and Configuration](#cell-0-setup-and-configuration)
2. [Cell 1: Directory Structure Creation](#cell-1-directory-structure-creation)
3. [Cell 2: Data Preparation and Format Conversion](#cell-2-data-preparation-and-format-conversion)
4. [Cell 3: YOLO Dataset Configuration](#cell-3-yolo-dataset-configuration)
5. [Cell 4: Model Training](#cell-4-model-training)
6. [Cell 5: Inference and Submission Generation](#cell-5-inference-and-submission-generation)

---

## Cell 0: Setup and Configuration

### Import Statements

```python
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
import shutil
from tqdm import tqdm
import yaml
from ultralytics import YOLO
import torch # GPU kontrolü için
```

**Explanation:**
- `os`: Operating system interface for file and directory operations (path joining, directory creation, file existence checks)
- `pandas as pd`: Data manipulation library for reading CSV files and working with DataFrames
- `sklearn.model_selection.train_test_split`: Function to split datasets into training and validation sets
- `PIL.Image`: Python Imaging Library for image processing (though not directly used in this notebook)
- `shutil`: High-level file operations (copying files)
- `tqdm`: Progress bar library to show progress during loops
- `yaml`: YAML parser for creating YOLO dataset configuration files
- `ultralytics.YOLO`: The YOLOv8 model class from Ultralytics library
- `torch`: PyTorch library, used here to check GPU availability

### Base Directory Configuration

```python
BASE_KAGGLE_DIR = r"c:\Users\Mert\Desktop\423"
```

**Explanation:**
- Defines the root directory of the project. The `r` prefix creates a raw string, preventing Python from interpreting backslashes as escape characters (important on Windows).

```python
DATASET_ROOT_DIR = os.path.join(BASE_KAGGLE_DIR, 'train')
```

**Explanation:**
- `os.path.join()`: Safely joins path components using the correct separator for the operating system
- Creates the path to the training data directory: `c:\Users\Mert\Desktop\423\train`

```python
IMAGES_DIR_KAGGLE = os.path.join(DATASET_ROOT_DIR, 'images')
```

**Explanation:**
- Points to the directory containing all training images: `c:\Users\Mert\Desktop\423\train\images`

```python
ANNOTATIONS_CSV_KAGGLE = os.path.join(DATASET_ROOT_DIR, 'train_data_normalize.csv')
```

**Explanation:**
- Path to the CSV file containing bounding box annotations. The CSV has columns: `img_name`, `cls` (class), `x1`, `y1`, `x2`, `y2` (normalized coordinates).

```python
WORKING_PROJECT_DIR = os.path.join(BASE_KAGGLE_DIR, 'yolo_outputs_local')
os.makedirs(WORKING_PROJECT_DIR, exist_ok=True)
```

**Explanation:**
- `WORKING_PROJECT_DIR`: Directory where all YOLO outputs (datasets, models, results) will be saved
- `os.makedirs(..., exist_ok=True)`: Creates the directory if it doesn't exist. `exist_ok=True` prevents errors if the directory already exists.

### GPU Detection and Configuration

```python
if torch.cuda.is_available():
    print(f"✓ GPU bulundu: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA Version: {torch.version.cuda}")
    print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    DEVICE = 'cuda'
else:
    print("⚠ GPU bulunamadı, CPU kullanılacak. (Eğitim çok yavaş olacaktır!)")
    print("  İpucu: PyTorch CUDA sürümünü yüklediğinizden emin olun:")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    DEVICE = 'cpu'
```

**Explanation:**
- `torch.cuda.is_available()`: Checks if CUDA (GPU support) is available in PyTorch
- If GPU is available:
  - `torch.cuda.get_device_name(0)`: Gets the name of GPU device 0
  - `torch.version.cuda`: Gets the CUDA version
  - `torch.cuda.get_device_properties(0).total_memory`: Gets total GPU memory in bytes. Dividing by `1024**3` converts to GB. `:.2f` formats to 2 decimal places.
  - Sets `DEVICE = 'cuda'` to use GPU for training
- If no GPU: Sets `DEVICE = 'cpu'` (training will be much slower)

```python
print(f"Temel Proje Dizini: {BASE_KAGGLE_DIR}")
print(f"Eğitim Veri Kök Dizini: {DATASET_ROOT_DIR}")
print(f"Eğitim İmaj Dizini: {IMAGES_DIR_KAGGLE}")
print(f"Eğitim Etiket CSV Dosyası: {ANNOTATIONS_CSV_KAGGLE}")
print(f"YOLO Proje Çalışma Dizini: {WORKING_PROJECT_DIR}")
```

**Explanation:**
- Prints all configured paths for verification and debugging purposes.

---

## Cell 1: Directory Structure Creation

### YOLO Dataset Directory Structure

```python
YOLO_DATASET_DIR = os.path.join(WORKING_PROJECT_DIR, 'yolo_dataset')
YOLO_IMAGES_DIR = os.path.join(YOLO_DATASET_DIR, 'images')
YOLO_LABELS_DIR = os.path.join(YOLO_DATASET_DIR, 'labels')
```

**Explanation:**
- YOLO requires a specific directory structure:
  - `yolo_dataset/`: Root dataset directory
  - `images/`: Contains image files
  - `labels/`: Contains annotation text files (one per image)

```python
os.makedirs(os.path.join(YOLO_IMAGES_DIR, 'train'), exist_ok=True)
os.makedirs(os.path.join(YOLO_IMAGES_DIR, 'val'), exist_ok=True)
```

**Explanation:**
- Creates `images/train/` and `images/val/` subdirectories for training and validation images

```python
os.makedirs(os.path.join(YOLO_LABELS_DIR, 'train'), exist_ok=True)
os.makedirs(os.path.join(YOLO_LABELS_DIR, 'val'), exist_ok=True)
```

**Explanation:**
- Creates `labels/train/` and `labels/val/` subdirectories for training and validation annotation files

```python
OUTPUTS_DIR = os.path.join(WORKING_PROJECT_DIR, 'outputs')
RUNS_DIR = os.path.join(OUTPUTS_DIR, 'runs_yolo')
SUBMISSIONS_DIR = os.path.join(OUTPUTS_DIR, 'submissions')
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
```

**Explanation:**
- `OUTPUTS_DIR`: Main outputs directory
- `RUNS_DIR`: Where YOLO training runs and model weights will be saved
- `SUBMISSIONS_DIR`: Where the final submission CSV file will be saved

---

## Cell 2: Data Preparation and Format Conversion

### Class Mapping Setup

```python
TARGET_CLASS_NAMES = ["pedestrian", "car", "traffic sign"]
class_to_id = {name: i for i, name in enumerate(TARGET_CLASS_NAMES)}
id_to_class = {i: name for i, name in enumerate(TARGET_CLASS_NAMES)}
```

**Explanation:**
- `TARGET_CLASS_NAMES`: List of the three object classes to detect
- `class_to_id`: Dictionary mapping class names to numeric IDs (e.g., `{"pedestrian": 0, "car": 1, "traffic sign": 2}`)
- `id_to_class`: Reverse mapping from IDs to class names (e.g., `{0: "pedestrian", 1: "car", 2: "traffic sign"}`)
- These mappings are needed because YOLO uses numeric class IDs, but the CSV uses class names

### CSV Annotation Loading

```python
try:
    df_annotations = pd.read_csv(ANNOTATIONS_CSV_KAGGLE)
    print(f"Etiket CSV dosyası başarıyla okundu: {ANNOTATIONS_CSV_KAGGLE}")
    print(f"Toplam {len(df_annotations)} etiket satırı bulundu.")
```

**Explanation:**
- `pd.read_csv()`: Reads the CSV file into a pandas DataFrame
- `len(df_annotations)`: Counts the number of rows (annotations) in the DataFrame
- Wrapped in `try-except` to handle file not found errors gracefully

```python
df_annotations.columns = df_annotations.columns.str.lower()
```

**Explanation:**
- Converts all column names to lowercase for consistency (handles cases where CSV might have uppercase column names)

```python
if 'cls' not in df_annotations.columns:
    raise ValueError(f"'cls' sütunu CSV dosyasında bulunamadı. Bulunan sütunlar: {df_annotations.columns.tolist()}")
```

**Explanation:**
- Validates that the required `cls` (class) column exists in the CSV
- Raises a descriptive error if missing, showing what columns were found

```python
df_annotations['cls'] = df_annotations['cls'].str.lower().str.strip()
```

**Explanation:**
- `.str.lower()`: Converts all class names to lowercase
- `.str.strip()`: Removes leading/trailing whitespace
- Ensures class names match exactly with `TARGET_CLASS_NAMES`

```python
df_annotations = df_annotations[df_annotations['cls'].isin(TARGET_CLASS_NAMES)]
```

**Explanation:**
- Filters the DataFrame to keep only rows where the class is in `TARGET_CLASS_NAMES`
- Removes any annotations for classes we're not interested in

```python
if df_annotations.empty:
    print(f"UYARI: CSV'deki hiçbir sınıf adı TARGET_CLASS_NAMES ({TARGET_CLASS_NAMES}) ile eşleşmedi veya filtreleme sonrası etiket kalmadı.")
else:
    print(f"Sadece hedef sınıfları ({TARGET_CLASS_NAMES}) içeren {len(df_annotations)} etiket satırı ile devam ediliyor.")
```

**Explanation:**
- Checks if filtering removed all annotations
- Provides informative messages about the filtering result

### Train/Validation Split

```python
all_image_names_in_csv = df_annotations['img_name'].unique()
```

**Explanation:**
- `.unique()`: Gets all unique image names from the CSV (one image can have multiple annotations/objects)

```python
split_file = os.path.join(DATASET_ROOT_DIR, 'train_val_split.csv')
if os.path.exists(split_file):
    print(f"Yüklüyorum: Akıllı train/val split dosyası: {split_file}")
    split_df = pd.read_csv(split_file)
    train_names = split_df[split_df['split'] == 'train']['img_name'].values
    val_names = split_df[split_df['split'] == 'val']['img_name'].values
    print(f"✓ Akıllı split kullanılıyor (zorluk bazlı, dengeli dağılım)")
else:
    print(f"UYARI: Akıllı split dosyası bulunamadı, rastgele split kullanılıyor.")
    print(f"  İpucu: 'create_smart_validation_split.py' çalıştırarak daha iyi bir split oluşturabilirsiniz.")
    train_names, val_names = train_test_split(all_image_names_in_csv, test_size=0.2, random_state=42)
```

**Explanation:**
- First tries to load a pre-made "smart" split file (if it exists)
  - Reads the split CSV which has columns `img_name` and `split` ('train' or 'val')
  - Filters to get train and validation image names separately
- If no smart split exists, uses `train_test_split()`:
  - `test_size=0.2`: 20% of images go to validation, 80% to training
  - `random_state=42`: Seed for reproducibility (same split every time)

```python
dataset_split_map = {'train': train_names, 'val': val_names}
```

**Explanation:**
- Creates a dictionary mapping split type to the list of image names for that split
- Makes it easy to iterate over both splits in a loop

### Coordinate Column Validation

```python
required_coord_cols = ['x1', 'y1', 'x2', 'y2']
if not all(col in df_annotations.columns for col in required_coord_cols):
    print(f"HATA: Gerekli koordinat sütunlarından ({required_coord_cols}) biri veya birkaçı CSV'de eksik.")
```

**Explanation:**
- Validates that all required bounding box coordinate columns exist
- `all(...)` returns `True` only if all columns are present

### Image and Label Processing Loop

```python
for split_type, image_name_list in dataset_split_map.items():
```

**Explanation:**
- Iterates over both 'train' and 'val' splits
- `split_type`: Either 'train' or 'val'
- `image_name_list`: List of image names for that split

```python
target_image_dir = os.path.join(YOLO_IMAGES_DIR, split_type)
target_label_dir = os.path.join(YOLO_LABELS_DIR, split_type)
```

**Explanation:**
- Sets destination directories for images and labels for the current split

```python
for img_name in tqdm(image_name_list):
```

**Explanation:**
- Loops through each image name in the current split
- `tqdm()`: Wraps the loop to show a progress bar

```python
original_image_path = os.path.join(IMAGES_DIR_KAGGLE, str(img_name))
yolo_image_save_path = os.path.join(target_image_dir, str(img_name))
yolo_label_filename = os.path.splitext(str(img_name))[0] + '.txt'
yolo_label_save_path = os.path.join(target_label_dir, yolo_label_filename)
```

**Explanation:**
- `original_image_path`: Full path to the source image
- `yolo_image_save_path`: Where to copy the image in YOLO format
- `os.path.splitext(str(img_name))[0]`: Removes file extension (e.g., "image.jpg" → "image")
- `yolo_label_filename`: Creates label filename by replacing extension with `.txt` (e.g., "image.jpg" → "image.txt")
- `yolo_label_save_path`: Full path where the label file will be saved

```python
if not os.path.exists(original_image_path):
    skipped_images_no_source += 1
    continue
```

**Explanation:**
- Checks if source image exists
- If not, increments counter and skips to next image

```python
try:
    shutil.copy2(original_image_path, yolo_image_save_path)
except Exception as e:
    continue
```

**Explanation:**
- `shutil.copy2()`: Copies the image file, preserving metadata
- Wrapped in try-except to handle any copy errors gracefully

### Annotation Conversion to YOLO Format

```python
img_annotations_for_current_image = df_annotations[df_annotations['img_name'] == img_name]
```

**Explanation:**
- Filters DataFrame to get all annotations (rows) for the current image
- One image can have multiple objects, so this returns multiple rows

```python
with open(yolo_label_save_path, 'w') as label_file:
```

**Explanation:**
- Opens the label file for writing (creates it if it doesn't exist)
- `with` statement ensures the file is properly closed after writing

```python
if not img_annotations_for_current_image.empty:
    for _, row in img_annotations_for_current_image.iterrows():
```

**Explanation:**
- Checks if there are any annotations for this image
- `iterrows()`: Iterates over each row in the filtered DataFrame
- `_`: Ignores the row index (we only need the row data)

```python
class_name_csv = row['cls']
if class_name_csv not in class_to_id:
    continue
class_id_yolo = class_to_id[class_name_csv]
```

**Explanation:**
- Gets the class name from CSV
- Validates it's in our target classes (safety check)
- Converts class name to numeric ID for YOLO format

```python
try:
    x1, y1, x2, y2 = float(row['x1']), float(row['y1']), float(row['x2']), float(row['y2'])
except ValueError:
    continue
```

**Explanation:**
- Extracts bounding box coordinates from CSV
- Converts to float (coordinates are normalized 0-1)
- Skips if conversion fails (invalid data)

### Coordinate Conversion: Corner to Center Format

**YOLO Format Explanation:**
- CSV format: `(x1, y1, x2, y2)` - top-left and bottom-right corners (normalized 0-1)
- YOLO format: `(class_id, x_center, y_center, width, height)` - center coordinates and dimensions (normalized 0-1)

```python
box_width_norm = x2 - x1
box_height_norm = y2 - y1
```

**Explanation:**
- Calculates width and height of the bounding box in normalized coordinates

```python
if box_width_norm <= 0 or box_height_norm <= 0:
    continue
```

**Explanation:**
- Validates that width and height are positive (invalid bounding box if not)

```python
x_center_norm = x1 + (box_width_norm / 2.0)
y_center_norm = y1 + (box_height_norm / 2.0)
```

**Explanation:**
- Calculates center coordinates:
  - X center = left edge + half width
  - Y center = top edge + half height

```python
x_center_norm = max(0.0, min(1.0, x_center_norm))
y_center_norm = max(0.0, min(1.0, y_center_norm))
width_norm = max(0.0, min(1.0, box_width_norm))
height_norm = max(0.0, min(1.0, box_height_norm))
```

**Explanation:**
- Clamps all values to [0.0, 1.0] range
- `max(0.0, ...)`: Ensures value is at least 0
- `min(1.0, ...)`: Ensures value is at most 1
- Prevents invalid coordinates that could cause training errors

```python
if width_norm == 0 or height_norm == 0:
    continue
```

**Explanation:**
- Final validation: skips boxes with zero width or height (even after clamping)

```python
label_file.write(f"{class_id_yolo} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
```

**Explanation:**
- Writes one line per object in YOLO format:
  - Format: `class_id x_center y_center width height`
  - `:.6f`: Formats floats to 6 decimal places
  - `\n`: Newline character

**Example YOLO label file content:**
```
0 0.512345 0.345678 0.123456 0.234567
1 0.789012 0.456789 0.098765 0.123456
```

---

## Cell 3: YOLO Dataset Configuration

### YAML Configuration Dictionary

```python
dataset_yaml_content = {
    'path': os.path.abspath(YOLO_DATASET_DIR),
    'train': 'images/train',
    'val': 'images/val',
    'nc': len(TARGET_CLASS_NAMES),
    'names': TARGET_CLASS_NAMES
}
```

**Explanation:**
- `path`: Absolute path to the dataset root directory (YOLO needs absolute paths)
- `train`: Relative path from `path` to training images
- `val`: Relative path from `path` to validation images
- `nc`: Number of classes (3 in this case)
- `names`: List of class names in order (must match class IDs)

```python
dataset_yaml_path = os.path.join(YOLO_DATASET_DIR, 'dataset.yaml')
```

**Explanation:**
- Path where the YAML configuration file will be saved

```python
with open(dataset_yaml_path, 'w') as f:
    yaml.dump(dataset_yaml_content, f, sort_keys=False, indent=2, default_flow_style=False)
```

**Explanation:**
- Opens file for writing
- `yaml.dump()`: Converts Python dictionary to YAML format
- `sort_keys=False`: Keeps dictionary order (important for YOLO)
- `indent=2`: Indents with 2 spaces for readability
- `default_flow_style=False`: Uses block style (not inline) for better readability

**Resulting YAML file:**
```yaml
path: c:\Users\Mert\Desktop\423\yolo_outputs_local\yolo_dataset
train: images/train
val: images/val
nc: 3
names:
- pedestrian
- car
- traffic sign
```

---

## Cell 4: Model Training

### Model and Training Configuration

```python
model_config = 'yolov8m.pt'
```

**Explanation:**
- `yolov8m.pt`: Pre-trained YOLOv8 Medium model weights
- YOLOv8 variants: `n` (nano), `s` (small), `m` (medium), `l` (large), `x` (xlarge)
- Medium is a good balance between speed and accuracy

```python
EPOCHS = 100
```

**Explanation:**
- Number of complete passes through the training dataset
- Higher epochs = more training, but risk of overfitting

```python
IMG_SIZE = 1280
```

**Explanation:**
- Input image size in pixels (images are resized to this)
- Larger size = better detection of small objects, but slower training and more GPU memory

```python
BATCH_SIZE = 2
```

**Explanation:**
- Number of images processed together in one forward/backward pass
- Smaller batch = less GPU memory, but slower training
- Set to 2 because 1280px images need more memory

```python
PROJECT_NAME_TRAIN = RUNS_DIR
EXPERIMENT_NAME = 'mth423_exp1_1280_100ep'
```

**Explanation:**
- `PROJECT_NAME_TRAIN`: Base directory for all training runs
- `EXPERIMENT_NAME`: Unique name for this specific training run
- YOLO will create: `RUNS_DIR/EXPERIMENT_NAME/` with weights, logs, plots

### Hyperparameters

```python
LEARNING_RATE = 0.01
```

**Explanation:**
- Initial learning rate: how large steps the optimizer takes
- Too high = unstable training, too low = slow convergence

```python
WEIGHT_DECAY = 0.0005
```

**Explanation:**
- L2 regularization coefficient: prevents overfitting by penalizing large weights

```python
MOMENTUM = 0.937
```

**Explanation:**
- SGD momentum: helps optimizer overcome local minima and converge faster

```python
WARMUP_EPOCHS = 3.0
```

**Explanation:**
- Number of epochs where learning rate gradually increases from 0 to `LEARNING_RATE`
- Helps stabilize early training

```python
BOX_LOSS_GAIN = 7.5
CLS_LOSS_GAIN = 0.5
DFL_LOSS_GAIN = 1.5
```

**Explanation:**
- Loss weights for different components:
  - `BOX_LOSS_GAIN`: Weight for bounding box localization loss (higher = prioritize accurate boxes)
  - `CLS_LOSS_GAIN`: Weight for classification loss (lower = less emphasis on class prediction)
  - `DFL_LOSS_GAIN`: Distribution Focal Loss weight (for better bounding box regression)

### Data Augmentation Parameters

```python
AUGMENT_MOSAIC = 1.0
```

**Explanation:**
- Mosaic augmentation probability: combines 4 images into one
- Helps model learn to detect objects at different scales and positions
- `1.0` = always applied

```python
AUGMENT_MIXUP = 0.1
```

**Explanation:**
- Mixup augmentation probability: blends two images together
- `0.1` = 10% chance of applying

```python
AUGMENT_FLIP_LR = 0.5
```

**Explanation:**
- Horizontal flip probability: mirrors images left-right
- `0.5` = 50% chance (common augmentation)

```python
AUGMENT_HSV_H = 0.015
AUGMENT_HSV_S = 0.7
AUGMENT_HSV_V = 0.4
```

**Explanation:**
- HSV color space augmentation:
  - `H` (Hue): ±0.015 range
  - `S` (Saturation): ±0.7 range
  - `V` (Value/Brightness): ±0.4 range
- Helps model be robust to lighting and color variations

```python
AUGMENT_TRANSLATE = 0.1
AUGMENT_SCALE = 0.5
```

**Explanation:**
- `TRANSLATE`: Shifts images by up to 10% in any direction
- `SCALE`: Scales images by ±50%
- Helps model handle objects at different positions and sizes

```python
AUGMENT_ERASING = 0.4
```

**Explanation:**
- Random erasing probability: randomly removes rectangular patches
- `0.4` = 40% chance
- Forces model to not rely on specific image regions

### GPU Memory Management

```python
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print(f"✓ GPU bellek temizlendi. Mevcut kullanım: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB / {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
```

**Explanation:**
- `torch.cuda.empty_cache()`: Clears unused GPU memory cache
- `torch.cuda.synchronize()`: Waits for all GPU operations to complete
- `torch.cuda.memory_allocated(0)`: Gets currently used GPU memory
- Helps prevent out-of-memory errors during training

### Model Loading

```python
model = YOLO(model_config)
```

**Explanation:**
- Loads the YOLOv8 model from the pre-trained weights file
- If file doesn't exist locally, downloads it automatically

### Training Execution

```python
results = model.train(
    data=dataset_yaml_path,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    project=PROJECT_NAME_TRAIN,
    name=EXPERIMENT_NAME,
    patience=15,
    device=DEVICE,
    ...
)
```

**Explanation:**
- `data`: Path to dataset YAML file
- `epochs`: Number of training epochs
- `imgsz`: Input image size
- `batch`: Batch size
- `project`: Base directory for outputs
- `name`: Experiment name (creates subdirectory)
- `patience=15`: Early stopping patience (stops if no improvement for 15 epochs)
- `device`: 'cuda' or 'cpu'

**Learning Rate Parameters:**
```python
lr0=LEARNING_RATE,
lrf=0.01,
```

**Explanation:**
- `lr0`: Initial learning rate
- `lrf`: Final learning rate factor (final LR = lr0 * lrf = 0.01 * 0.01 = 0.0001)
- Learning rate decays from `lr0` to `lr0 * lrf` during training

**Optimizer Parameters:**
```python
momentum=MOMENTUM,
weight_decay=WEIGHT_DECAY,
warmup_epochs=WARMUP_EPOCHS,
```

**Explanation:**
- Standard SGD optimizer parameters

**Loss Weights:**
```python
box=BOX_LOSS_GAIN,
cls=CLS_LOSS_GAIN,
dfl=DFL_LOSS_GAIN,
```

**Explanation:**
- Passes loss weights to the training function

**Augmentation Parameters:**
```python
mosaic=AUGMENT_MOSAIC,
mixup=AUGMENT_MIXUP,
copy_paste=AUGMENT_COPY_PASTE,
fliplr=AUGMENT_FLIP_LR,
hsv_h=AUGMENT_HSV_H,
hsv_s=AUGMENT_HSV_S,
hsv_v=AUGMENT_HSV_V,
degrees=AUGMENT_DEGREES,
translate=AUGMENT_TRANSLATE,
scale=AUGMENT_SCALE,
shear=AUGMENT_SHEAR,
perspective=AUGMENT_PERSPECTIVE,
erasing=AUGMENT_ERASING,
```

**Explanation:**
- All augmentation parameters passed to training function

**Other Settings:**
```python
amp=True,
fraction=1.0,
val=True,
plots=True,
save=True,
save_period=-1,
workers=4,
```

**Explanation:**
- `amp=True`: Automatic Mixed Precision training (faster, uses less memory)
- `fraction=1.0`: Use 100% of dataset (can reduce for quick tests)
- `val=True`: Run validation after each epoch
- `plots=True`: Generate training plots (loss curves, etc.)
- `save=True`: Save model checkpoints
- `save_period=-1`: Save only best and last models (not every N epochs)
- `workers=4`: Number of data loading worker threads

### Training Output

```python
best_model_path = os.path.join(PROJECT_NAME_TRAIN, EXPERIMENT_NAME, 'weights', 'best.pt')
```

**Explanation:**
- Path to the best model weights (lowest validation loss)
- Saved automatically by YOLO during training

---

## Cell 5: Inference and Submission Generation

### Configuration

```python
BEST_MODEL_PATH = os.path.join(RUNS_DIR, EXPERIMENT_NAME, 'weights', 'best.pt')
```

**Explanation:**
- Path to the trained model weights file (best checkpoint)

```python
TEST_IMAGES_DIR = os.path.join(BASE_KAGGLE_DIR, 'test', 'images')
```

**Explanation:**
- Directory containing test images for inference

```python
SUBMISSION_TEMPLATE_PATH = r"C:\Users\Mert\Desktop\test_empty_submission.csv"
```

**Explanation:**
- Path to the submission template CSV (defines required format and row count)

```python
SUBMISSION_FILE_PATH = os.path.join(SUBMISSIONS_DIR, 'my_submission.csv')
```

**Explanation:**
- Where the final submission file will be saved

```python
CONF_THRESHOLD = 0.15
```

**Explanation:**
- Confidence threshold: only predictions with confidence ≥ 0.15 are kept
- Lower = more detections (but more false positives)
- Higher = fewer detections (but more confident)

```python
IMG_SIZE_PREDICT = IMG_SIZE
```

**Explanation:**
- Use same image size for inference as training (for consistency)

```python
USE_TTA = False
```

**Explanation:**
- Test-Time Augmentation: applies augmentations and averages predictions
- `True` = better accuracy but slower
- `False` = faster inference

```python
MAX_ROWS_LIMIT = 27934
```

**Explanation:**
- Maximum number of rows allowed in Kaggle submission
- Submission will be rejected if exceeded

### Model Loading

```python
try:
    model = YOLO(BEST_MODEL_PATH)
    print("Eğitilmiş model başarıyla yüklendi.")
except Exception as e:
    print(f"HATA: Model yüklenirken bir sorun oluştu: {e}")
    raise
```

**Explanation:**
- Loads the trained model from the best weights file
- Error handling ensures we know if model loading fails

### Template Loading

```python
try:
    submission_df = pd.read_csv(SUBMISSION_TEMPLATE_PATH)
    print(f"Submission şablonu '{SUBMISSION_TEMPLATE_PATH}' başarıyla okundu.")
except FileNotFoundError:
    print(f"HATA: Submission şablon dosyası bulunamadı: {SUBMISSION_TEMPLATE_PATH}")
    raise
```

**Explanation:**
- Loads the submission template to understand required format
- Template has columns: `ID`, `img_name`, `cls`, `x1`, `y1`, `x2`, `y2`

### Prediction Loop

```python
final_submission_data = []
```

**Explanation:**
- List to store all submission rows (will be converted to DataFrame later)

```python
image_groups = submission_df.groupby('img_name')
```

**Explanation:**
- Groups template rows by image name
- Each image may have multiple rows in template (one per expected prediction)

```python
for img_name, group in tqdm(image_groups, desc="Test Görüntüleri İşleniyor"):
```

**Explanation:**
- Iterates over each unique image in the template
- `group`: DataFrame containing all template rows for this image
- `tqdm`: Shows progress bar

```python
image_path = os.path.join(TEST_IMAGES_DIR, img_name)
num_expected_preds = len(group)
current_img_preds = []
```

**Explanation:**
- `image_path`: Full path to test image
- `num_expected_preds`: Number of predictions expected for this image (from template)
- `current_img_preds`: List to store predictions for current image

### Model Inference

```python
if os.path.exists(image_path):
    try:
        results = model.predict(
            source=image_path,
            imgsz=IMG_SIZE_PREDICT,
            conf=CONF_THRESHOLD,
            device=DEVICE,
            verbose=False,
            augment=USE_TTA
        )
```

**Explanation:**
- Checks if image exists
- `model.predict()`: Runs inference on the image
  - `source`: Image path
  - `imgsz`: Image size (resizes to this)
  - `conf`: Confidence threshold
  - `device`: GPU or CPU
  - `verbose=False`: Suppresses detailed output
  - `augment`: Whether to use TTA

```python
boxes = results[0].boxes.xyxyn.cpu().numpy()
confs = results[0].boxes.conf.cpu().numpy()
cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
```

**Explanation:**
- `results[0]`: First (and only) result object (one image = one result)
- `boxes.xyxyn`: Bounding boxes in normalized format (x1, y1, x2, y2, all 0-1)
- `.cpu()`: Moves tensor from GPU to CPU
- `.numpy()`: Converts PyTorch tensor to NumPy array
- `conf`: Confidence scores (0-1)
- `cls`: Class IDs (integers: 0, 1, or 2)

### Prediction Processing

```python
for i in range(len(boxes)):
    x1, y1, x2, y2 = boxes[i]
    conf = confs[i]
    class_id = cls_ids[i]
    class_name = id_to_class.get(class_id, "unknown")
```

**Explanation:**
- Loops through each detected object
- Extracts coordinates, confidence, and class ID
- Converts class ID to class name using the mapping dictionary

```python
x1 = max(0.0, min(1.0, x1))
y1 = max(0.0, min(1.0, y1))
x2 = max(0.0, min(1.0, x2))
y2 = max(0.0, min(1.0, y2))
```

**Explanation:**
- Clamps coordinates to [0.0, 1.0] range (safety check)

```python
box_width = x2 - x1
box_height = y2 - y1
box_area = box_width * box_height

if box_area > 0.0001:  # Minimum area threshold (0.01% of image)
    current_img_preds.append([x1, y1, x2, y2, conf, class_name])
```

**Explanation:**
- Calculates box area
- Filters out very small boxes (likely false positives)
- `0.0001` = 0.01% of image area (very small threshold)
- Adds valid predictions to list: `[x1, y1, x2, y2, confidence, class_name]`

### Sorting and Filling Template

```python
current_img_preds.sort(key=lambda x: x[4], reverse=True)
```

**Explanation:**
- Sorts predictions by confidence (highest first)
- `key=lambda x: x[4]`: Uses 5th element (index 4) which is confidence
- `reverse=True`: Descending order (highest confidence first)

```python
for i in range(num_expected_preds):
    original_row_id = group['ID'].iloc[i]
    
    if i < len(current_img_preds):
        # Use prediction with its actual predicted class
        x1, y1, x2, y2, _, predicted_cls = current_img_preds[i]
        final_submission_data.append({
            'ID': original_row_id,
            'img_name': img_name,
            'cls': predicted_cls,
            'x1': x1,
            'y1': y1,
            'x2': x2,
            'y2': y2
        })
    else:
        # No prediction available, fill with -1
        template_cls = group['cls'].iloc[i]
        final_submission_data.append({
            'ID': original_row_id,
            'img_name': img_name,
            'cls': template_cls,
            'x1': -1,
            'y1': -1,
            'x2': -1,
            'y2': -1
        })
```

**Explanation:**
- Loops through expected number of predictions for this image
- `original_row_id`: Gets the ID from template (must be preserved)
- If we have a prediction (`i < len(current_img_preds)`):
  - Uses the prediction with its predicted class
  - `_`: Ignores confidence score (not needed in submission)
- If we don't have enough predictions:
  - Fills with `-1` coordinates (indicates no detection)
  - Uses template's placeholder class name

### Final Submission File Creation

```python
final_submission_df = pd.DataFrame(final_submission_data)
```

**Explanation:**
- Converts list of dictionaries to DataFrame

```python
final_submission_df = final_submission_df.sort_values(by='ID').reset_index(drop=True)
```

**Explanation:**
- Sorts by ID (required by Kaggle)
- `reset_index(drop=True)`: Resets index to 0, 1, 2, ... (removes old index)

```python
final_submission_df = final_submission_df[['ID', 'img_name', 'cls', 'x1', 'y1', 'x2', 'y2']]
```

**Explanation:**
- Ensures columns are in correct order (matches template format)

```python
final_submission_df.to_csv(SUBMISSION_FILE_PATH, index=False)
```

**Explanation:**
- Saves to CSV file
- `index=False`: Don't write row indices to CSV

### Statistics and Validation

```python
num_valid_predictions = len(final_submission_df[final_submission_df['x1'] != -1.0])
num_empty_predictions = len(final_submission_df[final_submission_df['x1'] == -1.0])
```

**Explanation:**
- Counts valid predictions (x1 != -1) and empty predictions (x1 == -1)

```python
row_limit_status = "✓ PASS" if len(final_submission_df) <= MAX_ROWS_LIMIT else "✗ FAIL - TOO MANY ROWS!"
```

**Explanation:**
- Checks if submission meets row limit requirement

```python
if num_valid_predictions > 0:
    class_counts = final_submission_df[final_submission_df['x1'] != -1.0]['cls'].value_counts()
    print("\nClass distribution:")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count} ({count/num_valid_predictions*100:.1f}%)")
```

**Explanation:**
- Calculates distribution of predicted classes
- Shows count and percentage for each class
- Helps verify model is detecting all classes

---

## Key Concepts Summary

### YOLO Format
- **Images**: Standard image files (JPG, PNG, etc.)
- **Labels**: Text files with one line per object
  - Format: `class_id x_center y_center width height`
  - All coordinates normalized to [0, 1]

### Coordinate Systems
- **CSV Format**: Corner coordinates `(x1, y1, x2, y2)` - top-left and bottom-right
- **YOLO Format**: Center coordinates `(x_center, y_center, width, height)`
- Conversion: `x_center = x1 + (x2-x1)/2`, `width = x2 - x1`

### Training Process
1. Data preparation: Convert CSV annotations to YOLO format
2. Dataset configuration: Create YAML file
3. Model training: Fine-tune pre-trained YOLOv8 on custom data
4. Inference: Use trained model to predict on test images
5. Submission: Format predictions according to competition requirements

### Important Hyperparameters
- **Image Size**: Larger = better small object detection, but slower
- **Batch Size**: Smaller = less GPU memory, but slower training
- **Learning Rate**: Controls training speed and stability
- **Confidence Threshold**: Balances precision and recall

---

## Troubleshooting Tips

1. **Out of Memory Errors**: Reduce `BATCH_SIZE` or `IMG_SIZE`
2. **Poor Detection**: Increase `EPOCHS`, adjust `CONF_THRESHOLD`, or improve data augmentation
3. **Missing Files**: Check all paths are correct, especially on Windows
4. **Slow Training**: Use GPU, reduce image size, or use smaller model variant

---

This documentation should provide a comprehensive understanding of every line of code in the notebook, suitable for explaining to professors in a class presentation.

