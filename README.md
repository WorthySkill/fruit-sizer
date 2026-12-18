# Photogrammetric Fruit Sizer

Measures fruit in millimetres from one photo taken with a calibrated camera, with a bank card on the table as reference, then gives a size grade and a tomato ripeness grade. It treats fruit as spheres standing on the table, not as flat discs, which matters a lot.

![demo](demo.gif)

## Result

Mean size error 1.2 mm over 135 fruits, against 11.65 mm if the fruit is treated as flat · calibration RMS 0.041 px

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/fruit-sizer
cd fruit-sizer
pip install -r requirements.txt
python main.py eval
python main.py calibrate boards/ --square 25
python main.py measure my_photo.jpg
```

## Files

| File | Purpose |
|---|---|
| `sizer.py` | card, pose, segmentation, sphere geometry |
| `scenes.py` | renders test scenes through a camera model |
| `main.py` | calibration, measuring, evaluation |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Real fruit photos from [Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset) rendered as spheres with known diameters through a lens model. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- 15 of 150 fruits touched a neighbour and were flagged, not measured.
- Expects a blue card on a plain table. Long fruit such as dates needs an ellipsoid model.
- Not yet tested on a real tabletop photo.

<!-- reflection -->

## What I learned

Treating the fruit as flat gave a much bigger error than anything in the segmentation, because the widest part sits above the table. Getting the geometry right mattered more than a cleaner mask.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
