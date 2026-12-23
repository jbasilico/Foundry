/*
 * File:            SoftConfidenceWeighted.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.confidence;

import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.learning.algorithm.AbstractSupervisedBatchAndIncrementalLearner;
import gov.sandia.cognition.learning.function.categorization.DefaultConfidenceWeightedBinaryCategorizer;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.Vectorizable;
import gov.sandia.cognition.statistics.distribution.UnivariateGaussian;
import gov.sandia.cognition.util.ArgumentChecker;

/**
 * Implements the Soft Confidence-Weighted (SCW) online learning algorithm for
 * a linear binary categorizer. Like the other confidence-weighted algorithms,
 * it keeps a Gaussian distribution over the weight vector, here with a full
 * covariance matrix, but its update is adaptive and soft so that it is more
 * robust to noise. An update happens whenever the example's margin is less
 * than phi times the standard deviation of the margin, where phi is the
 * quantile of the standard normal at the confidence.
 * <p>
 * The two variants from the paper differ only in how they compute the
 * mean's step size: {@link LinearSoftMargin} (SCW-I) and
 * {@link QuadraticSoftMargin} (SCW-II).
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
@PublicationReference(
    title="Exact Soft Confidence-Weighted Learning",
    author={"Jialei Wang", "Peilin Zhao", "Steven C. H. Hoi"},
    year=2012,
    type=PublicationType.Conference,
    publication="Proceedings of the 29th International Conference on Machine Learning (ICML)",
    url="http://icml.cc/2012/papers/86.pdf")
public abstract class SoftConfidenceWeighted
    extends AbstractSupervisedBatchAndIncrementalLearner<Vectorizable, Boolean, DefaultConfidenceWeightedBinaryCategorizer>
{

    /** The default aggressiveness is {@value}. */
    public static final double DEFAULT_AGGRESSIVENESS = 1.0;

    /** The default confidence is {@value}. */
    public static final double DEFAULT_CONFIDENCE = 0.75;

    /** The aggressiveness parameter (C in the paper), which trades off a
     *  conservative update against fitting the current example. Must be
     *  positive. */
    protected double aggressiveness;

    /** The confidence that an example is categorized correctly (eta in the
     *  paper). Must be between 0.5 and 1, exclusive. */
    protected double confidence;

    /** The quantile of the standard normal at the confidence (phi in the
     *  paper). Kept in step with the confidence by its setter. */
    protected double phi;

    /**
     * Creates a new {@link SoftConfidenceWeighted} with default parameters.
     */
    public SoftConfidenceWeighted()
    {
        this(DEFAULT_AGGRESSIVENESS, DEFAULT_CONFIDENCE);
    }

    /**
     * Creates a new {@link SoftConfidenceWeighted} with the given parameters.
     *
     * @param   aggressiveness
     *      The aggressiveness (C in the paper). Must be positive.
     * @param   confidence
     *      The confidence (eta in the paper). Must be between 0.5 and 1,
     *      exclusive.
     */
    public SoftConfidenceWeighted(
        final double aggressiveness,
        final double confidence)
    {
        super();

        this.setAggressiveness(aggressiveness);
        this.setConfidence(confidence);
    }

    @Override
    public DefaultConfidenceWeightedBinaryCategorizer createInitialLearnedObject()
    {
        return new DefaultConfidenceWeightedBinaryCategorizer();
    }

    @Override
    public void update(
        final DefaultConfidenceWeightedBinaryCategorizer target,
        final Vectorizable input,
        final Boolean output)
    {
        if (input != null && output != null)
        {
            this.update(target, input.convertToVector(), (boolean) output);
        }
        // else - Ignore bad inputs.
    }

    /**
     * Performs an update for the target using the given input and associated
     * label.
     *
     * @param   target
     *      The target to update.
     * @param   input
     *      The input value.
     * @param   label
     *      The label associated with the input.
     */
    public void update(
        final DefaultConfidenceWeightedBinaryCategorizer target,
        final Vector input,
        final boolean label)
    {
        // Get the mean and variance of the thing we will learn, which are
        // the parameters we will update.
        final Vector mean;
        final Matrix covariance;
        if (!target.isInitialized())
        {
            // Initialize the mean to zero and the covariance to the identity.
            final int dimensionality = input.getDimensionality();
            mean = VectorFactory.getDenseDefault().createVector(dimensionality);
            covariance = MatrixFactory.getDenseDefault().createIdentity(
                dimensionality, dimensionality);

            target.setMean(mean);
            target.setCovariance(covariance);
        }
        else
        {
            mean = target.getMean();
            covariance = target.getCovariance();
        }

        // Compute the margin (m_t) and its variance (v_t).
        final double actual = label ? +1.0 : -1.0;
        final double margin = actual * input.dotProduct(mean);
        final Vector covarianceTimesInput = input.times(covariance);
        final double marginVariance = covarianceTimesInput.dotProduct(input);

        // The loss is positive when the margin is less than phi standard
        // deviations of the margin, which is when the step size is positive.
        final boolean positiveLoss =
            margin < this.phi * Math.sqrt(marginVariance);
        if (positiveLoss)
        {
            final double alpha = this.calculateAlpha(margin, marginVariance);
            final double beta = this.calculateBeta(marginVariance, alpha);

            // The covariance times the input is from before this update, as
            // both updates need.
            mean.scaledPlusEquals(alpha * actual, covarianceTimesInput);

            final Matrix covarianceUpdate = covarianceTimesInput.outerProduct(
                covarianceTimesInput);
            covarianceUpdate.scaleEquals(-beta);
            covariance.plusEquals(covarianceUpdate);
        }
        // else - The loss is zero, so there is no update.
    }

    /**
     * Calculates the step size for updating the mean (alpha in the paper).
     *
     * @param   margin
     *      The margin of the example (m in the paper).
     * @param   marginVariance
     *      The variance of the margin (v in the paper). Positive when the
     *      loss is positive.
     * @return
     *      The step size for the mean. Non-negative.
     */
    protected abstract double calculateAlpha(
        final double margin,
        final double marginVariance);

    /**
     * Calculates the step size for updating the covariance (beta in the
     * paper). It is the same for both variants of the algorithm.
     *
     * @param   marginVariance
     *      The variance of the margin (v in the paper). Must be positive.
     * @param   alpha
     *      The step size for the mean.
     * @return
     *      The step size for the covariance.
     */
    protected double calculateBeta(
        final double marginVariance,
        final double alpha)
    {
        // The paper's u is the square of this value.
        final double v = marginVariance;
        final double alphaVPhi = alpha * v * this.phi;
        final double sqrtU = 0.5
            * (-alphaVPhi + Math.sqrt(alphaVPhi * alphaVPhi + 4.0 * v));
        return alpha * this.phi / (sqrtU + alphaVPhi);
    }

    /**
     * Gets the aggressiveness parameter (C in the paper), which trades off a
     * conservative update against fitting the current example.
     *
     * @return
     *      The aggressiveness. Must be positive.
     */
    public double getAggressiveness()
    {
        return this.aggressiveness;
    }

    /**
     * Sets the aggressiveness parameter (C in the paper), which trades off a
     * conservative update against fitting the current example.
     *
     * @param   aggressiveness
     *      The aggressiveness. Must be positive.
     */
    public void setAggressiveness(
        final double aggressiveness)
    {
        ArgumentChecker.assertIsPositive("aggressiveness", aggressiveness);
        this.aggressiveness = aggressiveness;
    }

    /**
     * Gets the confidence that an example is categorized correctly (eta in
     * the paper).
     *
     * @return
     *      The confidence. Must be between 0.5 and 1, exclusive.
     */
    public double getConfidence()
    {
        return this.confidence;
    }

    /**
     * Sets the confidence that an example is categorized correctly (eta in
     * the paper). Also sets phi.
     *
     * @param   confidence
     *      The confidence. Must be between 0.5 and 1, exclusive.
     */
    public void setConfidence(
        final double confidence)
    {
        ArgumentChecker.assertIsInRangeExclusive(
            "confidence", confidence, 0.5, 1.0);
        this.confidence = confidence;
        this.phi = UnivariateGaussian.CDF.Inverse.evaluate(
            confidence, 0.0, 1.0);
    }

    /**
     * Gets phi, the quantile of the standard normal at the confidence. It is
     * set with the confidence.
     *
     * @return
     *      The value of phi. Positive.
     */
    public double getPhi()
    {
        return this.phi;
    }

    /**
     * The first variant of Soft Confidence-Weighted learning (SCW-I), which
     * penalizes the loss linearly, so the aggressiveness caps the step size
     * for the mean.
     *
     * @since   4.1.0
     */
    public static class LinearSoftMargin
        extends SoftConfidenceWeighted
    {

        /**
         * Creates a new {@link LinearSoftMargin} with default parameters.
         */
        public LinearSoftMargin()
        {
            this(DEFAULT_AGGRESSIVENESS, DEFAULT_CONFIDENCE);
        }

        /**
         * Creates a new {@link LinearSoftMargin} with the given parameters.
         *
         * @param   aggressiveness
         *      The aggressiveness (C in the paper). Must be positive.
         * @param   confidence
         *      The confidence (eta in the paper). Must be between 0.5 and 1,
         *      exclusive.
         */
        public LinearSoftMargin(
            final double aggressiveness,
            final double confidence)
        {
            super(aggressiveness, confidence);
        }

        @Override
        protected double calculateAlpha(
            final double margin,
            final double marginVariance)
        {
            final double m = margin;
            final double v = marginVariance;
            final double phiSquared = this.phi * this.phi;
            final double psi = 1.0 + phiSquared / 2.0;
            final double zeta = 1.0 + phiSquared;
            final double alpha = (-m * psi + Math.sqrt(
                m * m * phiSquared * phiSquared / 4.0 + v * phiSquared * zeta))
                / (v * zeta);
            return Math.min(this.aggressiveness, Math.max(0.0, alpha));
        }

    }

    /**
     * The second variant of Soft Confidence-Weighted learning (SCW-II), which
     * penalizes the squared loss, so the aggressiveness smoothly shrinks the
     * step size for the mean.
     *
     * @since   4.1.0
     */
    public static class QuadraticSoftMargin
        extends SoftConfidenceWeighted
    {

        /**
         * Creates a new {@link QuadraticSoftMargin} with default parameters.
         */
        public QuadraticSoftMargin()
        {
            this(DEFAULT_AGGRESSIVENESS, DEFAULT_CONFIDENCE);
        }

        /**
         * Creates a new {@link QuadraticSoftMargin} with the given
         * parameters.
         *
         * @param   aggressiveness
         *      The aggressiveness (C in the paper). Must be positive.
         * @param   confidence
         *      The confidence (eta in the paper). Must be between 0.5 and 1,
         *      exclusive.
         */
        public QuadraticSoftMargin(
            final double aggressiveness,
            final double confidence)
        {
            super(aggressiveness, confidence);
        }

        @Override
        protected double calculateAlpha(
            final double margin,
            final double marginVariance)
        {
            final double m = margin;
            final double v = marginVariance;
            final double phiSquared = this.phi * this.phi;
            final double n = v + 1.0 / (2.0 * this.aggressiveness);
            final double gamma = this.phi
                * Math.sqrt(phiSquared * m * m * v * v
                + 4.0 * n * v * (n + v * phiSquared));
            final double alpha = (-(2.0 * m * n + phiSquared * m * v) + gamma)
                / (2.0 * (n * n + n * v * phiSquared));
            return Math.max(0.0, alpha);
        }

    }

}
