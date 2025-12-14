# NOMA Backscatter Communication Network Training Framework

### Set Up Virtual Environment

#### Using Python venv

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip
pip install -r requirements.txt
```

Run training for all agents with default settings(80 episodes):

```bash
python train.py
```
