SVS 40x -> 20x experimental patch support

This version accepts SVS slides with 0.20-0.55 um/px, including 0.252 and 0.2527.
Coordinates for TITAN are computed on a virtual 0.5 um/px canvas. OpenSlide
reads native coordinates at a pyramid level suitable for ~20x and resizes to
512x512. It does not change the frozen CONCH/TITAN model weights.

This is a functional compatibility patch, NOT a validated equivalence claim.
Differences in image resampling, tissue detection and scanner processing may
change embeddings. Do not use results clinically or claim external validation.

Close previous server before launching START.bat. Use only deidentified slides.
If the terminal shows an error, send the exact error text.
