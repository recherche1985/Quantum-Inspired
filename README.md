# Quantum-Inspired
Quantum-Inspired Multimodal Retrieval Framework for Digital Libraries
📋 Table of Contents
System Requirements

Step-by-Step Installation

Dataset Setup

Running the Code

Troubleshooting

Expected Results

Customization

🖥️ System Requirements
Minimum Requirements
Operating System: Windows 10/11, Linux, or macOS

Python: 3.8 or higher

RAM: 8GB minimum

Storage: 10GB free space

Internet Connection: For downloading dependencies

Recommended Requirements
CPU: 4+ cores

GPU: NVIDIA GPU with CUDA support

RAM: 16GB

Storage: 20GB free space

🚀 Step-by-Step Installation
Step 1: Install Python
Windows:

Download Python from python.org

Run the installer

CRITICAL: Check "Add Python to PATH"

Click "Install Now"

Verify Installation:

python --version

Should show: Python 3.9.13 or similar

Step 2: Create Project Directory
mkdir D:\WIT
cd D:\WIT

Step 3: Download the Code
 Download quantum.py directly
Save the quantum.py file to D:\WIT\
Step 4: Set Up Virtual Environment
# Create virtual environment
python -m venv quantum_env

# Activate environment
quantum_env\Scripts\activate

You should see: (quantum_env) D:\WIT>

Step 5: Install Dependencies
# Install PyTorch with CUDA (if you have NVIDIA GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117

# Or CPU-only version (if no GPU)
pip install torch torchvision torchaudio

# Install other dependencies
pip install transformers pandas pillow tqdm scikit-learn

# Fix NumPy version for compatibility
pip install numpy==1.23.5

Step 6: Verify Installations
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "import transformers; print('Transformers version:', transformers.__version__)"
python -c "import pandas; print('Pandas version:', pandas.__version__)"

📁 Dataset Setup
Step 7: Download WIT Dataset
Visit WIT Dataset GitHub
Download the dataset files
Or use this sample structure:

Step 8: Create Dataset Structure
# Create necessary directories
mkdir D:\WIT\wit_dataset
mkdir D:\WIT\wit_dataset\images

Our folder structure should look like:

D:\WIT\
├── quantum.py
└── wit_dataset\
    ├── wit_v1.train.all-1percent_sample.tsv
    └── images\
        ├── image1.jpg
        ├── image2.jpg
        └── ...

Step 9: Prepare Sample Data (If No Real Dataset)
Create a file D:\WIT\wit_dataset\sample_data.tsv with this content:

caption_reference_description	image	page_title	image_url
"A black cat sitting"	cat.jpg	"Cat"	https://example.com/cat.jpg
"Sunset at the beach"	beach.jpg	"Beach"	https://example.com/beach.jpg
"A beautiful mountain"	mountain.jpg	"Mountain"	https://example.com/mountain.jpg
"A red car"	car.jpg	"Car"	https://example.com/car.jpg

🏃‍♂️ Running the Code
Step 10: Set Environment Variables
# Required for Windows compatibility
set KMP_DUPLICATE_LIB_OK=TRUE
set TOKENIZERS_PARALLELISM=false

Step 11: Run the Quantum Retrieval System
# Basic execution
python quantum.py

# With specific parameters (if supported)
python quantum.py --epochs 10 --batch_size 32
