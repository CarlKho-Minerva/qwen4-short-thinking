# Teaching Qwen4 to stop saying "Hmm" without teaching it anything

This morning I gave Qwen4 1,160 practice problems, and it started a new line of its thinking with "Hmm" 3,161 times. That's almost three Hmms a problem, from a model whose makers say it already thinks "markedly more concise" than the last one. It also opened 669 lines with "Actually" and 542 with "Alternatively", which is a lot of second-guessing for something that got 97% of last year's AIME right.

Some of those Hmms are the model catching a real mistake. A lot of them are the model walking back, for the fourth time, to check an answer it already had. You pay for every one of those words in seconds. So the question for this race is simple. Can we take the Hmm out of the model the same way people took the "no" out of it?

## First, how the "no" came out

Here's the part people find surprising. When Qwen4 reads your message, every word becomes a list of 2,048 numbers inside the model, and that list gets nudged and rewritten by 40 layers in a row. Researchers noticed in 2024 that right before a model refuses, that list *leans the same way* every time. It's like a compass needle that swings toward "I can't help with that" a moment before the words come out.

You find the needle by comparing averages. Average the model's numbers on a few hundred harmful prompts, average them on a few hundred harmless ones, and subtract. What's left points at "about to refuse". Let's call that the refusal direction.

The clever bit comes next, and it isn't training. Every layer that writes into those 2,048 numbers gets edited so it can't write along that one direction anymore. It's like taking one colour channel out of a photo editor: you can still paint anything, just never in that shade. OpenUncensored did exactly this to Qwen4 within hours of its release. Their whole change is two directions, removed from 78 of the model's weight tables in layers 8 to 33, and it fits in a 1.3 MB file next to a 114 GB model. The other thread here checked their arithmetic on two layers and matched their published weights on 99.995% of values.

<details markdown="1"><summary>The formula, when you want it</summary>

For each weight table W that writes into the 2,048 numbers, with B holding the direction (or directions) and s the strength:

W′ = W − s · B · Bᵀ · W

In words: work out how much of what this layer would write points along the direction, and subtract that much, times s. With s = 1 the layer can no longer write that way at all. OpenUncensored used s = 1.5, which overshoots a little so the model leans slightly the other way.

</details>

## The same trick, pointed at "Hmm"

Qwen4 thinks in steps separated by blank lines, and each step opens with a word that tells you what kind of step it is. Can the refusal recipe work on that? I think so, with different groups. One group is the moment right before a step that opens with Wait, Hmm, Actually, Alternatively or "Let me double-check". The other is the moment right before an ordinary step, the "so the area is 12" kind. Subtract the averages and you get a direction that means "about to second-guess myself".

It needs two clean-ups before it's safe to remove. The first is that part of that difference just means "this is reasoning", which you obviously don't want to delete. A paper from August found that if you skip this step, the model thinks 43% less but gets 3.5 points worse on hard science questions, while doing it properly gave 21% less thinking at the *same* accuracy, which is the version worth having. The second is that the new direction has to sit at right angles to the refusal directions, so the two edits don't undo each other. After that it's the same weight edit as before, on a band of layers, at some strength.

## Why it might not work (it didn't)

Is every Hmm wasted? No. Sometimes the model says "Wait" because it just divided by the wrong number, and a model that can't doubt itself will ship that wrong answer with total confidence, which is worse than a slow right one. That's the real risk, and it's why nothing gets chosen by feel.

The plan is boring on purpose. Try a handful of strengths and layer bands on practice problems only, measure thinking length and accuracy for each, and keep the setting that thinks least without getting worse. Then run it once, on a test set I locked this morning before measuring anything (GPQA-Diamond, AIME 2026, a slice of MMLU-Pro and an instruction-following test). The rule for shipping was written down first, too. It has to cut thinking by at least 10% on average and lose no more than 1.5 points of accuracy, or the model card doesn't claim it's faster.

## What the numbers say so far

Plain Qwen4 is already good and mostly brief. On last year's AIME problems at the default effort it got 93 to 97% right, and the typical answer used 1,800 to 4,000 thinking tokens. On easy math the typical answer used 184, which is less than this paragraph.

The interesting part is the tail. One AIME answer in ten ran past 18,000 to 28,000 tokens, and two hit the 81,920-token ceiling without finishing. Those runaway answers are the bad part, because almost all of your waiting happens inside them, so that's where a cut would show up. If the edit only trims a few Hmms off answers that were short anyway, nobody will feel it.

## What happened when I took the Hmm out

It got worse, and in the funniest possible way. With the direction removed, Qwen4 didn't stop second-guessing itself. It stopped being able to *finish*. On hard math its thinking grew by 40 to 70%, and when I pushed harder and flipped the direction, it rambled for about 30,000 tokens a problem, three times its usual, while its score on AIME fell from about 90% to 70%. Turning the direction *up* instead did nothing useful either.

So what is the Hmm for? My best guess is that it's less a doubt than a checkpoint. "Hmm, is this right?" is also how the model notices that yes, it is right, and it can stop now. Take the checkpoint away and it just keeps walking, like someone who can't leave the house because they're no longer allowed to check whether the stove is off.

That's the opposite of what the papers found on older, wordier models, and it means this edit doesn't ship. The rule I wrote down this morning says a 10% cut or no claim. A 40% increase is not a 10% cut.

## So we do it the way Swift did

UkisAI's Swift never edited a direction. They found the words that set off overthinking, then fine-tuned the model with a penalty every time it used them, and later added reinforcement learning to win back accuracy. That got them 58% fewer thinking tokens on Qwen3.8. Training changes the model's habits everywhere, which an edit to one lean in one place can't do.

My first try at training was simple. Qwen4 answered about 3,000 training problems eight times each, I kept its *shortest correct* answer to each one, and a small add-on to the weights learned to write like that. On practice problems it looked great: 43% less thinking, and accuracy didn't move.

## Then it met the locked test

It lost. The model did think 35% less on the questions I'd locked away in the morning. But it also got 3.4 points less accurate, and the rule I'd written down allowed 1.5. On AIME 2026 it fell from 92.5% to 87.5%. Was it at least better than turning Qwen4's own effort dial down to "low"? No. The dial saves 22% of the thinking for 1.1 points, which is a better deal than mine. So that model isn't being published as anything.

Why did the practice problems lie to me? I think it's mostly because I tried six settings and kept the best-looking one, which is a reliable way to fool yourself. I built a harder practice set afterwards, and it *still* said the failed model was fine. That's the bad news about practice sets, and it's why the locked test exists.

## Where the thinking actually goes

Here's what I should have looked at first. On the practice AIME problems, 15% of the answers held 71% of all the thinking. Most answers are short. A few run away, for 16,000 tokens or more, and those few are nearly the whole bill. My model had been carefully shortening the short answers, which is where the accuracy lived, and leaving the runaways alone. It's like trying to save money by buying cheaper toothpaste while the rent goes unpaid.

So the next version does the opposite. Normal answers are left exactly as they are. For each runaway answer I stopped the model at several points along the way and asked, three times, "if you had to answer right now, what would you say?" In about half of them it already had the right answer less than halfway through. In 58 of them it had the right answer and then talked itself out of it, which is my favourite number of the day. Those answers get cut at the point where the model already knew, and a new add-on is learning from them now.

Whatever the locked test says about that one, it will be the second model those questions have seen, and its card will say so. The Hmm, it turns out, was doing two jobs. Sometimes it was how the model knew to stop. And sometimes it was how it argued itself out of being right.
