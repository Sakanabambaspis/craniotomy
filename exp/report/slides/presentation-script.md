aist4010 presentation script, craniotomy
target under 6 min, aim about 5 min 30 sec

slide 1  0:00-0:21
This is Craniotomy, a project that validates the faithfulness of Natural Language Autoencoders. They turn a neural network activation into English, yet nobody has checked if those claims are true, or if failed tests just mean bad training, so I test both on a chess model with exact ground truth.

slide 2  0:21-0:44
current NLA checks never test truth and mix up method failure with bad training. a verbalizer writes English from an activation and a reconstructor rebuilds it, so current tests only check if the activation matches, never if the words are true. I compare three things on chess, exact game records, linear probes, and an activation-only verbalizer.

slide 3  0:44-1:08
our chess setup gives exact truth and zero leakage. we take 2,000 games and 71,495 white-to-move positions from Karvonen 25.7 million parameter chess model, split by game, with 95 percent confidence intervals on 2,000 test positions. a layer-5 linear probe reads the board at 96.2 percent versus 67.6 percent on shuffled labels, alongside Karvonen 98.8 percent reference probe.

slide 4  1:08-1:41
the main result is positive, properly trained, a half-billion-parameter NLA reads board state well. our baseline hits 98.3 percent token accuracy and 100 percent valid syntax, with 90.7 percent of piece claims true, 83.5 percent accuracy on moved pieces, and 35.0 percent exact boards, above the probe at 29.0 percent, in a careful comparison against a 96.9 percent probe caption, later reaching 95.2 percent precision and 51.2 percent exact, over half of all 64-square boards exact from one 512-number vector.

slide 5  1:41-2:00
this accuracy is not opening memorization. a dummy model reciting the starting board already gets 94.2 percent in moves 1 to 4, so our verbalizer adds 5.8 points. by moves 35 to 60, that dummy drops to 6.5 percent, while our verbalizer stays at 76.4 percent.

slide 6  2:00-2:27
when the verbalizer makes mistakes, they are mostly small spatial slips on information the chess model already has. across 4,306 wrong claims, 95.6 percent put a real piece slightly off its square, averaging 1.78 king-moves away versus 2.92 by chance, and 4.4 percent invent pieces. Karvonen's sharper 98.8 percent probe, which catches endgame pieces better, puts 92.3 percent of errors on squares the probe reads right.

slide 7  2:27-2:54
second, the usual round-trip score, Fraction of Variance Explained or FVE, does not track truth, even on 100 percent true captions. passing true captions through the reconstructor keeps 95.0 percent square accuracy, below a linear guess from the true board at 96.5 percent, yet FVE scores captions higher, 0.671 versus 0.531. because the reconstructor only reads the final token, deleting one period drops FVE by 0.966.

slide 8  2:54-3:21
because FVE is misaligned, optimizing it with RL fails to help truth even with room to improve. keeping the reconstructor frozen and tuning the verbalizer leaves our 50k-position model near 90.9 percent precision while exact boards drop toward 31 percent. from a weak 5k-position start at 57.3 percent, RL nearly doubles FVE to 0.090 while recall and exact boards drop, whereas more supervised training improves everything.

slide 9  3:21-3:48
next, we ask about the chess model next move and Stockfish position score. we add a question token and first check with a linear probe if the model even stores those answers. move destination rises from 38.3 percent at layer 5 to 49.0 percent at layer 7, well above the 25.2 percent board-only guess, while position score barely beats guessing from the board alone.

slide 10  3:48-4:13
the verbalizer follows that same pattern. moving from layer 5 to layer 7 drops board precision from 73.4 to 58.5 percent, compared to 86.7 percent when trained only on board questions, while exact next-move jumps from 14.6 to 21.6 percent, getting the piece type right 84.7 percent of the time. position score hits 61.9 percent, barely above the 60.0 percent board-only guess.

slide 11  4:13-4:41
three quick checks show what drives accuracy. in one training pass, scaling the verbalizer 6 times from 0.5B to 3B adds only 1.2 points. reading from a noisier earlier layer, layer 3, drops precision to 64.7 percent and lifts model-inherited errors from 18.9 to 30.0 percent. training on probe captions instead of true boards hits 87.8 percent precision only by skipping uncertain pieces.

slide 12  4:41-5:17
lastly, better architecture and test-time search give big gains without cheating. making the reconstructor read every word in the caption instead of only the final token lifts true-caption FVE to 0.708 and fixes the period bug, holding 0.741 to 0.740. giving the verbalizer a stronger adapter, 32 tokens, and full tuning hits 93.7 percent precision. remember how RL failed with this reconstructor, the truth signal was there all along, just broken as an RL reward. picking the best of eight samples reaches 95.2 percent precision, 91.5 percent on moved pieces, and 51.2 percent exact boards.

slide 13  5:17-5:45
to wrap up, properly trained 0.5B NLAs are mostly faithful on board state, hitting 95.2 percent precision, 91.5 percent moved-piece accuracy, and 51.2 percent exact boards, with 92.3 percent of errors on probe-right squares. FVE misranks even 100 percent true captions, and frozen-reconstructor RL fails where Best-of-8 works. scope limits are frozen RL versus joint training, bundled upgrades, fixed phrasing, linear-probe limits, and white-to-move only. thats it. thx.
