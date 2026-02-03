# Image Classifier Project - Command Line Tools

This project provides command-line tools to train and use a deep learning image classifier for flower species recognition.

## Files

- **train.py** - Train a new neural network on a dataset of images
- **predict.py** - Use a trained network to predict the class of an input image
- **Development Notebook** - Jupyter notebook with complete development workflow

## Requirements

```bash
pip install torch torchvision numpy pillow matplotlib
```

## Usage

### Training a Model

Basic training:
```bash
# Quick training test (2 epochs)
python train.py flowers --epochs 2 --arch resnet50 --gpu
```

Advanced training with custom parameters:
```bash
python train.py flowers --arch vgg16 --learning_rate 0.001 --hidden_units 512 --epochs 20 --gpu
```

**Arguments:**
- `data_directory` (required): Path to folder containing train/valid/test subdirectories
- `--save_dir`: Directory to save checkpoints (default: current directory)
- `--arch`: Model architecture - resnet50, vgg13, or vgg16 (default: resnet50)
- `--learning_rate`: Learning rate (default: 0.001)
- `--hidden_units`: Number of hidden units in classifier (default: 1024)
- `--epochs`: Number of training epochs (default: 10)
- `--dropout`: Dropout rate (default: 0.3)
- `--gpu`: Use GPU for training (if available)

**Example Output:**
```
Using device: cuda
Loading data from flowers...
Training samples: 6552
Validation samples: 818
Test samples: 819

Building resnet50 model with 1024 hidden units...

Training on cuda...
Architecture: resnet50
Initial learning rate: 0.001
Epochs: 15

Epoch 1/15.. Train loss: 2.456.. Valid loss: 1.234.. Valid accuracy: 0.645
Epoch 2/15.. Train loss: 1.876.. Valid loss: 0.987.. Valid accuracy: 0.712
...
```

### Making Predictions

Basic prediction:
```bash
python predict.py flowers/test/1/image_06743.jpg checkpoint.pth
```

Prediction with category names and top-K results:
```bash
python predict.py flowers/test/1/image_06743.jpg checkpoint.pth --top_k 5
```

**Arguments:**
- `image_path` (required): Path to the image file
- `checkpoint` (required): Path to the trained model checkpoint
- `--top_k`: Return top K most likely classes (default: 5)
- `--category_names`: JSON file mapping class IDs to category names
- `--gpu`: Use GPU for inference (if available)

**Example Output:**
```
Using device: cuda

Loading model from checkpoint.pth...
Model loaded successfully

Analyzing image: flowers/test/1/image_06743.jpg
Returning top 5 predictions...

Predictions:
------------------------------------------------------------
1. pink primrose             (Class: 1  )  Probability: 0.9234
2. hard-leaved pocket orchid (Class: 10 )  Probability: 0.0421
3. canterbury bells          (Class: 3  )  Probability: 0.0198
4. sweet pea                 (Class: 67 )  Probability: 0.0087
5. english marigold          (Class: 102)  Probability: 0.0031
------------------------------------------------------------

Most likely class: pink primrose with probability 0.9234
```

## Model Architectures

The training script supports three pretrained architectures:

1. **ResNet50** (default)
   - Deeper residual network
   - Good balance of accuracy and speed
   - Recommended for most use cases

2. **VGG16**
   - Classic architecture
   - Slower but very accurate
   - Good for when accuracy is critical

3. **VGG13**
   - Lighter version of VGG16
   - Faster training
   - Good for quick experiments

## Project Structure

```
project/
├── train.py                 # Training script
├── predict.py              # Prediction script
├── flowers/                # Dataset directory
│   ├── train/             # Training images
│   ├── valid/             # Validation images
│   └── test/              # Test images
├── cat_to_name.json       # Category name mapping
├── checkpoint.pth         # Saved model (after training)
└── Image_Classifier.ipynb # Development notebook
```

## Notes

- The model expects images organized in subdirectories by class (ImageFolder format)
- Training data is automatically augmented (rotation, flipping, color jitter)
- The model implements early stopping to prevent overfitting
- Learning rate scheduling automatically reduces LR when validation loss plateaus
- GPU training is significantly faster if CUDA is available

## Troubleshooting

**CUDA out of memory:**
- Reduce batch size in the code (currently set to 32)
- Use CPU mode (remove --gpu flag)

**Low accuracy:**
- Increase number of epochs
- Try different architectures
- Adjust learning rate
- Increase hidden units

**Slow training:**
- Use GPU (--gpu flag)
- Reduce number of epochs
- Use ResNet50 instead of VGG architectures
