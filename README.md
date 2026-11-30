# ASL Alphabet Translator

A local Streamlit interface for the project's trained ResNet18 ASL Alphabet
classifier. It can classify an uploaded image or a camera snapshot, show the top
five predicted classes, and append the selected class to a letter sequence.
Optional automatic voice output and a manual repeat/stop control use the local
`pyttsx3` speech engine; no paid or network speech service is used.

The sequence builder supports the alphabet, `space`, `del`, and `nothing` model
classes. It does not perform continuous video recognition or translate ASL
grammar. In particular, J and Z require movement and cannot be reliably
recognized from a single still image.

## Run locally

Use Python 3.10 or later. Install PyTorch and torchvision for your platform
following the official PyTorch installation selector, then install the remaining
project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

The app loads weights from `models/asl_resnet18_weights.pth` and model
configuration from `models/asl_metadata.json`. Keep both files in place. The
saved evaluation report and confusion matrix are displayed when available.

## Tests

```powershell
python -m unittest discover -s tests
```
