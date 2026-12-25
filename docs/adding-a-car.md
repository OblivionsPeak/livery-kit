# Adding a car

Forge has to know where every part of the paint sheet lands on the car. It learns that by showing five test paints in iRacing's Paint
Shop and photographing each one, from four angles. You do this once per car, in about five minutes.

## Before you start

- Run `Setup.bat` first. The graphics card and model files are not needed for this part.
- Type your customer ID under **Cars...** in Forge.
- **Quit Trading Paints** (right-click its icon by the clock). It manages the same paint folder.
- Use a single monitor's worth of window: the whole iRacing window must be visible, with nothing on top of it.
- Turn off anything that draws over the screen or changes its colours: overlays, Night light, HDR and colour filters.
- Make the iRacing window large. More pixels give a better measurement. The included cars were taken at about 2560 x 1400.

## 1. Add the car (skip this if it is already in the list)

1. In iRacing open the Paint Shop on the car, press **Download Template** and unzip it.
2. In Forge press **Cars... > Add a new car...** and choose the `.psd`.
3. Give it a name, then its paint folder: the folder iRacing uses for that car inside `Documents\iRacing\paint`, such as `dallarap217`.

Forge finds the panels and works out which left panel matches which right one. If the car is already in the list, press **Set up from template...** instead.

## 2. Take the screenshots

1. In iRacing open the Paint Shop on **that car**. Forge cannot tell which car you have open.
2. Switch on **Show Custom Paint**.
3. In Forge pick the car, press **Take screenshots...** and then **OK**. A black window opens and waits.
4. Click the iRacing window and frame the car, in this order. Fill the picture, but keep the whole car inside it.

   | | Angle | |
   |---|---|---|
   | 1 | Overhead | straight down; Forge cannot measure the car without this one |
   | 2 | Front | straight on, a little above the bonnet |
   | 3 | Front 3/4 | |
   | 4 | Rear 3/4 | the **same side** of the car as angle 3 |

5. At each angle press **F9** and take your hands off the mouse. The car changes paint five times. **Wait for the beep** before you move. If the view does move, you hear a low beep and Forge takes that angle again.
6. After the fourth angle your own paint goes back and the black window starts measuring. Leave it open until it finishes.

**F8** finishes early. If the window closed half-way, press **Take screenshots...** again: it offers to put your paint back.

## 3. Check it

The black window ends with `Saved 4 of 4 views`, and each angle shows its grid match. The included cars score well above the 45% that is the least Forge accepts.
If an angle is missing or scores well below the others, press **One angle...** and take just that one again: move closer, and check that nothing covered the window.

Then make a simple test livery, such as `white body with red accents`, and look at it in the sim before you trust the car.

**One angle... > Side** adds a fifth angle, straight side-on. It is optional, and helps on cars with large flat flanks.

## Share your screenshots

Please do: the next person then only needs the template. Send a pull request, or open an issue with a zip, holding just these:

```
cars/<car>/car.json
cars/<car>/islands.npz
cars/<car>/local/views/
```

Forge has already cut the pictures down to the car itself. **Do not send anything else from `local`**: the other files there are copied from
iRacing's template and are not ours to share.
