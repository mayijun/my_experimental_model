import Mathlib

/-!
C49: target-query/source routing for cross-modal prediction.

The reader name describes target/query modality first and source modality
second: `img_from_txt` reads text source into image queries, while
`txt_from_img` reads image source into text queries. These finite routing
statements only prevent swapping the two isomorphic modules. They do not prove
that either reader learns semantics, that gradients are nonzero, or that
training improves retrieval, anti-collapse, or convergence.
-/

namespace CrossPredictionRouting

inductive Modality where
  | image
  | text
  deriving DecidableEq

structure Route where
  target : Modality
  query : Modality
  source : Modality
  reader : String
  deriving DecidableEq

def imageTargetRoute : Route :=
  { target := .image, query := .image, source := .text, reader := "img_from_txt" }

def textTargetRoute : Route :=
  { target := .text, query := .text, source := .image, reader := "txt_from_img" }

def correct : Route → Bool
  | r => r.target == r.query &&
      ((r.target == .image && r.source == .text && r.reader == "img_from_txt") ||
       (r.target == .text && r.source == .image && r.reader == "txt_from_img"))

theorem image_target_route_correct : correct imageTargetRoute = true := by
  decide

theorem text_target_route_correct : correct textTargetRoute = true := by
  decide

theorem image_target_route_query_is_image : imageTargetRoute.query = .image := rfl
theorem image_target_route_source_is_text : imageTargetRoute.source = .text := rfl
theorem text_target_route_query_is_text : textTargetRoute.query = .text := rfl
theorem text_target_route_source_is_image : textTargetRoute.source = .image := rfl

/-- Swapping readers without swapping query/source is explicitly rejected. -/
theorem swapped_image_reader_incorrect :
    correct { imageTargetRoute with reader := "txt_from_img" } = false := by
  decide

theorem swapped_text_reader_incorrect :
    correct { textTargetRoute with reader := "img_from_txt" } = false := by
  decide

end CrossPredictionRouting
