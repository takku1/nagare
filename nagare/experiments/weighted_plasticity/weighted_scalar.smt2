; Counterexample search over exact reals for scalar weighted-RLS stationarity.
; This is a scalar algebra certificate, not a proof of PyTorch or benchmark wins.
(set-logic QF_NRA)
(declare-const m Real)
(declare-const p Real)
(declare-const k Real)
(declare-const v Real)
(declare-const w Real)
(assert (> p 0))
(assert (>= w 0))
(define-fun D () Real (+ 1 (* w p k k)))
(define-fun numerator () Real (+ (* m D) (* w p k (- v (* m k)))))
; Multiply gradient=0 by p*D to remove denominators.
(define-fun gradient_numerator () Real
  (+ (- numerator (* m D)) (* p w k (- (* k numerator) (* v D)))))
; A counterexample violates denominator positivity or stationarity.
(assert (or (<= D 0) (not (= gradient_numerator 0))))
(check-sat)
