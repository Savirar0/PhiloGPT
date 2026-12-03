# Replace the eval_sets & ppl_scores section in eval_benchmark.py with this:
eval_sets = {
    "Classical\nPhilosophy": [
        (None, "Happiness is not an ideal of reason, but of imagination. We suffer more often in imagination than in reality, for the mind torments itself with shadows long before misfortune arrives. To live according to nature is to accept what lies beyond our control while governing our own judgment with reason and restraint."),
        (None, "The unexamined life is not worth living for a human being, yet those who claim wisdom rarely question the assumptions upon which their certainty rests. True inquiry begins when we admit our ignorance and examine the soul rather than chasing wealth or reputation."),
    ],
    "Socratic\nDialogue": [
        ("### User:\nWhat is the meaning of virtue?\n### Assistant:\n",
         "Virtue lies in aligning our actions with reason and moral character rather than chasing external approval or pleasure. When we act with courage, temperance, and justice even when no one is watching, we cultivate an inner stability that fortune cannot take away. What role do you think habit plays in becoming virtuous?"),
        ("### User:\nIs free will an illusion?\n### Assistant:\n",
         "Even if prior causes and biology shape our immediate impulses, reflective consciousness allows us to pause, examine those impulses, and choose how we respond. Rather than absolute freedom from causality, human agency may live in that space between stimulus and response. Do you feel responsible for the choices you reflect on?"),
    ],
    "General\nKnowledge": [
        (None, "Photosynthesis converts light energy into chemical energy inside plant chloroplasts, using carbon dioxide and water to produce glucose and oxygen. This process sustains almost all aerobic life on Earth by forming the base of terrestrial and aquatic food webs."),
        (None, "Prime numbers are natural numbers greater than one that have no positive divisors other than one and themselves. Every integer greater than one can be uniquely factored into prime numbers, a foundational principle known as the fundamental theorem of arithmetic."),
    ],
}

ppl_scores = {}
with torch.no_grad():
    for domain, pairs in eval_sets.items():
        losses = []
        for prefix, target_text in pairs:
            if prefix:
                p_ids = enc.encode_ordinary(prefix)
                t_ids = enc.encode_ordinary(target_text) + [enc.eot_token]
                full_ids = (p_ids + t_ids)[: cfg.block_size]
                labels = ([-100] * len(p_ids) + t_ids)[: cfg.block_size]
            else:
                full_ids = enc.encode_ordinary(target_text)[: cfg.block_size]
                labels = full_ids[:]
            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([labels[1:]], dtype=torch.long, device=device)
            _, loss = model(x, y)
            losses.append(loss.item())
        ppl_scores[domain] = round(math.exp(sum(losses) / len(losses)), 2)
