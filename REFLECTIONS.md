# BootlegPictures: Reflections

**AI Methods for Business, DDB Master, Amsterdam University of Applied Sciences, 2026-2027**
**Team:** Audrey, Luca, Idrees, JP

---

Each team member wrote their own reflection below. Every reflection covers what the member did, what went well, what they would do differently, and honest, constructive feedback for each teammate.

## Audrey (SQ1)

Everyone in our team brought something the group needed, but everyone also has one thing to improve, including me. I also looked at how I worked with each person, because feedback goes both ways.

Luca kept the group on track. He stuck to the planning and always knew what was done and what still had to happen, which helped us see where we were.
His communication could be better. He did not really share his progress or changes, so we sometimes found out later than we should have. Because all notebooks use the same cleaned data, others could keep working with an old version. I could also have asked him for updates more often. In a next project, I would advise him to give a short update in the group chat after every work session, with what he finished, what he changed in shared files and what he is doing next.

JP was really important for the team spirit. He made it fun to work together, which kept the motivation up during a busy period.
He sometimes came late to meetings. That meant things had to be explained twice or decisions were made without him, which cost the group time. As a group, we could also have made clearer agreements about start times. My advice to him would be to be on time, or to let the group know beforehand when he will be late.

Idrees knew a lot, was always positive and helped anyone who got stuck. His help also made the harder parts of the project easier for me to understand.
His communication was the weak point for me. When he changed or decided something, we did not always know what or why. Because he built the master table, an unexplained change could affect everyone's model without us noticing. It would help if he wrote down his decisions and changes, for example in the README, so the rest of the group can follow them.

Audrey (myself)
I helped with the planning and organising, so we had a good overview of the tasks and deadlines.
I could sometimes be negative when I did not fully understand something. That did not help the atmosphere and slowed me down, because I kept struggling on my own. The help was there, but I did not always ask in time. Next time, I want to ask questions earlier when something is unclear, and try to stay positive when something is difficult.

## Luca (SQ2)

My part was the downside-risk question: will a film lose money in cinemas? I built the shared feature set (imputation, outlier flags, director and cast history), the review embeddings with SVD, and the flop models and explainability. At the end I also helped combine everyone's work into the final notebooks. The biggest thing I learned is how easily leakage gets into a pipeline. Features like the number of reviews or a model fitted on all years look harmless, but they quietly use information you would not have at the moment of the decision. Thinking "what do we know on the day we bid?" changed how I built every step.

What went less well was the start. We spent too long on a first business question that descriptive statistics could already answer, and we had to reframe it halfway through, which meant redoing work. If I did this again, I would first take the time to understand what the course expects and test our question against the brief before writing any code. I used Claude as a coding assistant throughout and marked its contributions. It made me faster, but it could not tell us whether our question was a good one.

Idrees built the cleaning pipeline and the master dataset that all four models depend on, and he kept the team on board with a constant stream of ideas. Sometimes, though, he put pressure on the group when it wasn't needed. I would suggest raising a concern together with a concrete proposal, so his energy turns into action instead of stress.

Audrey planned the notebook structure and was always clear about the status of the project and her part, which made coordinating easier. As a next step, I would suggest she takes on a larger share of the technical integration, so her organising role is backed by hands-on experience with the full pipeline.

JP worked on the cleaning and the transformer features and kept everyone motivated towards the deadline. He was sometimes late to meetings or missed them, so decisions had to be repeated. A short message with his update when he can't make it would keep everyone in sync.

## Idrees (SQ3)

My part was SQ3, predicting whether critics will like a film before any reviews come out. I also cleaned the Metacritic categories and built the master table that the whole team used for their models.

During the classes I tried to follow the tutorials and take notes, so I understood what needed to be done and what we should focus on. This helped me a lot later, because whenever I had to make a decision in my notebooks I kinda knew what was expected.

Our teamwork was good. We all had the same goal, and we tried to finish everything together. When something was unclear we asked each other questions, so we were all on the same page.

To be honest with myself, my teammates thought I would take the lead and manage the project, but I didn't have the facilities for that. Next time I want to step up and lead, even if I don't feel 100% ready.

If I have to be critical of my teammates:

JP was always a team player and helped in every part. Whenever someone had extra load, he tried to help. My feedback is that he was often late, so he could plan to finish things earlier than the deadline. That way, even if something goes wrong, he is still on time.
Audrey planned things out, which was one of the reasons we could finish our parts at the same time while we were also working on other projects. Her communication could have been clearer, though. Sharing more often what she is working on and where she is stuck would help the rest of the team.
Luca has good ideas, and his way of working made our teamwork more efficient. Not everyone understands his ideas the first time, so he could take his time and explain them in different ways. That way the whole team learns, not just him.

Overall, it was a good team experience.

## JP (SQ4)

My part was SQ4: will audiences like the film? I also matched the sales data to the Metacritic films, cleaned the plot summaries, and built the shared notebook that turns the critic reviews into numbers with DistilBERT. For SQ4 I built three models (linear regression, random forest and a neural network), a decision rule for audience picks, and the SHAP and counterfactual explanations. I used Claude as a coding assistant and marked those cells.

What I liked most was learning how to work with a lot of data: taking a big dataset, making sense of it, and asking what decisions you can actually make from it. That is a big part of why I applied for this program. What I found hardest was how confusing it can get, and how hard coding really is.

Now that I have this experience, next time I would take more initiative. I was unfamiliar with this kind of work, so I followed more than I led. I would also focus early on what exactly the problem is and identify problems sooner, which is something we struggled with as a team.

Feedback for my teammates:

Luca is very responsible. When he had a task, it was done on time. His work could sometimes feel a bit rushed, so my advice would be to take a bit more time with it.

Idrees was almost like our team captain and a good leader. He kept us on track. He sometimes overthinks things a little, so my advice would be to trust his first judgement more and make decisions a bit quicker.

Audrey is a very good communicator and always kept the team updated. She could be a little unsure about her own work, so my advice would be to be more confident in the work she does.
