# GitHub delivery status

The generated source is ready on local branch feature/complete-colab-pipeline, based on existing repository commit 1062ba1267ac6a41180e7233f2b7d194ae739379.

GitHub delivery was attempted but not completed:

- The connected GitHub integration rejected branch creation with HTTP 403, Resource not accessible by integration.
- Direct Git could not resolve github.com in this execution environment.
- No remote source changes, remote branch creation or public deployment are claimed.

To finish after providing a connection with repository write access, push the prepared branch. Alternatively, clone the repository on a machine with GitHub access, create feature/complete-colab-pipeline from the original base, extract the source ZIP into that clone, install requirements-dev.txt, then run scripts/push_to_github.ps1.

After the push succeeds, the README master-Colab link will work. Before that, it points to a branch that does not yet exist remotely. Colab notebooks default to that branch, so publish it before running them through GitHub.

No raw House CSVs are included in the new source package. Keep them in the configured Google Drive folder.
