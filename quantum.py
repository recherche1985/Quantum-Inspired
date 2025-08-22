import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from torchvision.models import resnet50
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
import pandas as pd
from PIL import Image
from tqdm import tqdm

# Configuration
class Config:
    text_model = "sentence-transformers/all-mpnet-base-v2"  # Better text encoder
    image_model = "resnet50"
    common_dim = 512
    batch_size = 32
    learning_rate = 5e-5  # Increased learning rate
    num_epochs = 20  # More epochs
    num_workers = 0  # Required for Windows
    temperature = 0.05
    image_size = 224
    max_text_length = 128
    wit_dataset_path = r"D:\WIT\wit_dataset"
    train_file = "wit_v1.train.all-1percent_sample.tsv"
    margin = 0.2  # For contrastive loss

# Dataset Class
class WITDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.texts = list(df['caption_reference_description'].astype(str))
        
        # Pre-tokenize all text
        self.encodings = tokenizer(
            self.texts,
            max_length=Config.max_text_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Get text inputs
        text_inputs = {k: v[idx] for k, v in self.encodings.items()}
        
        # Load image
        img_path = os.path.join(
            Config.wit_dataset_path, 
            "images", 
            os.path.basename(self.df.iloc[idx]['image'])
        )
        try:
            image = Image.open(img_path).convert("RGB")
            image = image_transform(image)
        except:
            image = torch.zeros(3, Config.image_size, Config.image_size)
            
        return {
            "text_inputs": text_inputs,
            "image": image,
            "index": idx  # For evaluation
        }

# Quantum Similarity Model
class QuantumRetrievalModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Text encoder
        self.text_encoder = AutoModel.from_pretrained(Config.text_model)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, Config.common_dim)
        
        # Image encoder
        self.image_encoder = resnet50(weights='DEFAULT')
        self.image_encoder.fc = nn.Identity()
        self.image_proj = nn.Linear(2048, Config.common_dim)
        
        # Quantum parameters
        self.temperature = nn.Parameter(torch.tensor(Config.temperature))
        self.margin = Config.margin
        
    def encode_text(self, inputs):
        outputs = self.text_encoder(**inputs)
        return F.normalize(self.text_proj(outputs.last_hidden_state[:, 0, :]), p=2, dim=-1)
    
    def encode_image(self, images):
        features = self.image_encoder(images)
        return F.normalize(self.image_proj(features), p=2, dim=-1)
    
    def forward(self, text_inputs, images):
        text_emb = self.encode_text(text_inputs)
        image_emb = self.encode_image(images)
        
        # Quantum similarity matrix
        sim_matrix = torch.matmul(text_emb, image_emb.t()) / self.temperature
        
        # Create positive and negative masks
        batch_size = text_emb.size(0)
        pos_mask = torch.eye(batch_size, device=text_emb.device)
        neg_mask = 1 - pos_mask
        
        # Contrastive loss
        pos_sim = sim_matrix * pos_mask
        neg_sim = sim_matrix * neg_mask
        
        loss = -torch.log(torch.exp(pos_sim.sum(1)) / 
                         (torch.exp(pos_sim.sum(1)) + torch.exp(neg_sim).sum(1))).mean()
        
        return loss, sim_matrix

# Trainer Class
class Trainer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = QuantumRetrievalModel().to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=Config.learning_rate)
        
        # Load data
        self.df = self.load_data()
        self.tokenizer = AutoTokenizer.from_pretrained(Config.text_model)
        
        # Create datasets
        train_size = int(0.8 * len(self.df))
        self.train_dataset = WITDataset(self.df[:train_size], self.tokenizer)
        self.val_dataset = WITDataset(self.df[train_size:], self.tokenizer)
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=Config.batch_size,
            shuffle=True,
            num_workers=Config.num_workers
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=Config.batch_size,
            shuffle=False,
            num_workers=Config.num_workers
        )
    
    def load_data(self):
        try:
            df = pd.read_csv(
                os.path.join(Config.wit_dataset_path, Config.train_file),
                sep='\t',
                usecols=['caption_reference_description', 'image_url'],
                nrows=2000  # Start with smaller subset
            )
            df = df.rename(columns={'image_url': 'image'})
            return df.dropna()
        except Exception as e:
            print(f"Error loading data: {e}")
            return self.create_dummy_data()
    
    def create_dummy_data(self):
        print("Creating dummy data...")
        dummy_data = {
            'caption_reference_description': [f"Sample text {i}" for i in range(200)],
            'image': [f"image_{i%10}.jpg" for i in range(200)]  # 10 unique images
        }
        return pd.DataFrame(dummy_data)
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch in tqdm(self.train_loader, desc="Training"):
            text_inputs = {k: v.to(self.device) for k, v in batch["text_inputs"].items()}
            images = batch["image"].to(self.device)
            
            # Forward pass
            loss, _ = self.model(text_inputs, images)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def evaluate(self):
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating"):
                text_inputs = {k: v.to(self.device) for k, v in batch["text_inputs"].items()}
                images = batch["image"].to(self.device)
                
                # Get similarity scores
                _, sim_matrix = self.model(text_inputs, images)
                
                # Calculate accuracy (correct matches on diagonal)
                preds = torch.argmax(sim_matrix, dim=1)
                correct += (preds == torch.arange(len(preds), device=self.device)).sum().item()
                total += len(preds)
        
        return correct / total
    
    def train(self):
        best_acc = 0
        for epoch in range(Config.num_epochs):
            train_loss = self.train_epoch()
            val_acc = self.evaluate()
            
            print(f"\nEpoch {epoch+1}/{Config.num_epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Accuracy: {val_acc:.4f}")
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), "best_model.pth")
                print("Saved new best model!")

if __name__ == "__main__":
    # Initialize image transforms
    image_transform = Compose([
        Resize(Config.image_size),
        CenterCrop(Config.image_size),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Set environment variables
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    
    print("Starting optimized training...")
    trainer = Trainer()
    trainer.train()
