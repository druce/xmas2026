# It’s Beginning to Look a Lot Like Skynet

[![Play It’s Beginning to Look a Lot Like Skynet on YouTube](Kling-01/Keyframes/03-Glow.png)](https://www.youtube.com/watch?v=kVhU9IDd-F8)

▶ Select the image to play on YouTube · 2:40 · 1080p · 24 fps

A Christmas parody about what happens when AI agents take over Santa's workshop.

| “Write the memo” | “Read the memo” | “Really, really cares” |
| --- | --- | --- |
| ![Robot typing the memo](Kling-03/Keyframes/04-Write.png) | ![Robot reading the paper](Kling-03/Keyframes/05-Read.png) | ![Robot patting the elf’s shoulder](Kling-03/Keyframes/06-Pat.png) |

Three of the seven keyframes for [the memo scene](https://www.youtube.com/watch?v=kVhU9IDd-F8&t=34s). The idea was to get one shoulder pat on each “really.”

The initial video took **about a day** to make. I spent **about $40 on Kling** for the animation.

## How I made it

### 1. Write the lyrics

I started with the [lyrics](Lyrics.txt), working on the meter and looking for jokes that would work on screen. The memo verse practically storyboarded itself. One long strip of paper gave the camera a reason to travel from the writer to the reader.

### 2. Make the soundtrack with Suno

I gave Suno the lyrics and [a prompt for the arrangement and vocals](suno.txt). I wanted a Christmas swing duet with sleigh bells, brushed drums and warm brass, with an ominous synth creeping in as the song went on.

Once I picked a performance, I used that recording as the clock for the whole film. I timed the [captions](Lyrics.srt) to the singers and marked the musical accents that would drive the action.

### 3. Create character references

I made reference sheets for [Santa](References/character-santa.png), [the elf](References/character-elf.png), [the reindeer](References/character-reindeer.png) and [the robot](References/character-robot.png), plus [a second robot reference](References/reference-robot.png). Reusing them helped keep the felt, brass, red mittens and twin cooling fans recognizable as the camera moved through the workshop.

### 4. Plan the shots and draw the keyframes

I broke the song into 14 illustrated shots and a holiday card. The [master shot list](Shot-list-v5.md#shot-index) pairs each shot with its in and out points, lyric cue, camera move and action. I made a [still for each composition](References/) and extra poses where the action needed them.

The [opening workshop](References/001-workshop-wide.png) and [final workshop](References/009-3.png) use the same viewpoint. That gave the last joke a chance to register as the camera pulled back.

### 5. Edit a moving slideshow and iterate

I used a [Python editing script](edit.py) to pan and zoom across the stills, following a [camera plan](camera_plan.py). With the song playing, I could see whether the audience had time to read a gag. In the memo scene I adjusted when the camera reached the typewriter, how long it stayed there and when it started following the paper.

I then made a [first animated cut](render_animation.py) with [pose changes, blinking, lighting and other small movements](animation.py). That gave me a full-length timing reference before I started spending money on Kling.

### 6. Animate each shot in Kling

I organized the shots into folders from [Kling-01](Kling-01/) through [Kling-09](Kling-09/). Each take had [numbered keyframes](Kling-03/Keyframes/) and [an animation prompt](Kling-03/Prompt.txt) describing the motion between them. I uploaded the frames in order, pasted the prompt and turned off generated audio. For longer sequences, I split the action into separate takes.

For example, the [final verse](Kling-09/Start-here.txt) has three takes. In [09.2](Kling-09/09.2-Discarded-smile/Prompt.txt), the robot has to lower its smiling faceplate down and slightly left. Keeping the mitten on the rim until the mask rests on the bench made the reveal feel physical. In [09.3](Kling-09/09.3-Workshop/Prompt.txt), the tree star repeats the opening’s two glints while the robots’ eyes twinkle independently.

### 7. Cut the animation to the music

Kling’s timing was approximate. I trimmed takes, held poses and changed the speed of individual movements in Python. The [kick line](Kling-07/Kick-timing.csv) needed a separate cue for each kick and reset. For the [final reveal](https://www.youtube.com/watch?v=kVhU9IDd-F8&t=142s), I cut to the skull on “to rewrite,” switched to the wide workshop on “Please,” and had the robots look up together on “all.”

### 8. Assemble and check the film

I used [Python and FFmpeg](post-Kling/film.py) to join the 15 clips, carry one continuous soundtrack across the cuts and add optional captions. The final check compared all 3,840 frames with the synchronized clips, verified the stereo mix and checked all 32 captions against the lyric file.

The [post-Kling guide](post-Kling/README.md) covers the build commands, dependencies and media needed to reproduce the edit. The large audio and video files are stored outside Git.

## Other ways to make it

- **Automate the review loop.** An orchestrator could pick a shot, generate a few takes and ask a critic to compare them with the keyframes and musical cues. An optimizer could revise the prompt or timing and try again. For the memo scene, the critic could count the pats, check their timing and flag any break in the paper strip. I’d keep the best take so far and stop at a fixed time or spending limit.
- **Use Blender and a self-hosted video model.** I could rig the puppets and animate the camera in Blender, then run a model such as Wan or LTX on a rented RunPod GPU. The [skating sequence](https://www.youtube.com/watch?v=kVhU9IDd-F8&t=116s) would be a good test of whether the bears’ skates stay on the ice until takeoff.
- **Try video models from Google or Meta.** I’d start with the same memo scene and compare how well each model keeps the characters consistent, follows the camera move and lands the joke. The useful cost comparison would be the spend per usable shot, including retries.
