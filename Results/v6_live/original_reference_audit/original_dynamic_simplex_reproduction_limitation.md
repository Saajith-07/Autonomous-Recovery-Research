# Original Dynamic Simplex Reproduction Limitation

## Reference system

Luo et al., Dynamic Simplex: Balancing Safety and Performance
in Autonomous Cyber Physical Systems, ACM/IEEE ICCPS 2023.

DOI: 10.1145/3576841.3585934

Official repository:
https://github.com/BaitingLuo/Dynamic_Simplex

Verified commit:
cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb

## Reproduction investigation

The original source repository, documentation, local model
inventory, Git history and specified public GitHub endpoints
were inspected during Steps 74 and 91.

The following required pretrained artifacts were not found
in the audited local project:

- epoch=24.ckpt
- VAE_Interpolation_1000_3.pth

The official Learning by Cheating documentation references
the epoch=24.ckpt model through a Weights & Biases project.
The user reported that the linked page was inaccessible.
The exact reason for the access failure was not independently
established.

The public repository tree contains controller-selector and
state-LSTM checkpoints. Their availability does not substitute
for the missing performance-controller and VAE weights.

The investigation does not establish that the missing files
are unavailable through every possible authorized source.

## Reproduction decision

Exact execution and reproduction of the original Dynamic
Simplex implementation have not been established.

To avoid unverified checkpoint substitution, unnecessary
environment changes and inaccurate experimental claims,
the project proceeds with its existing matched baselines.

No replacement implementation is represented as the original
published Dynamic Simplex system.

## Research claim restrictions

The proposed framework may be compared directly against
the implemented and evaluated baselines using matched evidence.

The project must not claim experimentally demonstrated
superiority over the original Dynamic Simplex system.

Independent V5 predictive improvement over V4 is supported
by paired parent-episode bootstrap analysis. This does not
establish superior closed-loop vehicle recovery.

Recovery availability optimization remains unresolved.

## Future work

Obtain the original pretrained artifacts through an
authorized source or the authors, verify checkpoint
compatibility, reconstruct an isolated execution environment
and perform matched closed-loop experiments.

Author contact has not been performed in this step.

Real-world vehicle safety certification remains outside
the scope of the present simulation-based research.
