# Taking damage photos

About 20 minutes with a phone. Aim for **20 different items, 4 photos each: 80 photos.**

1. Pick 20 cheap things you were going to throw away: a paper cup, cardboard box, plastic bottle, food packet, old book, worn shirt, pen, tin can, egg carton, old cable.
2. Take **2 photos before** damaging it: one close, one from further away.
3. Damage it: crush, tear, dent, bend or snap it.
4. Take **2 photos after**, from different angles.

**Stay safe:** do not break glass, ceramics, batteries, sprays or anything electrical. If something is already broken, photograph it as it is.

**Vary it:** different rooms, daylight and lamp light, tidy and messy backgrounds. A few slightly blurry photos are useful. Keep faces, addresses and bills out of the picture.

## Where to put them

Make one folder per item in `data/private/damage/`, which Git ignores:

```
data/private/damage/paper cup/before/
data/private/damage/paper cup/after/
```

Name each folder after the item in plain English. File names do not matter.

Each item stays wholly in either training or testing, so ADRIAN is never tested on an item it has seen.
