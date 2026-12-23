/*
 * File:            LogisticProximalFollowTheRegularizedLeader.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.perceptron;

import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.learning.algorithm.AbstractSupervisedBatchAndIncrementalLearner;
import gov.sandia.cognition.learning.function.categorization.LinearBinaryCategorizer;
import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorEntry;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.Vectorizable;
import gov.sandia.cognition.util.ArgumentChecker;
import gov.sandia.cognition.util.ObjectUtil;

/**
 * An implementation of the Follow-the-Regularized-Leader Proximal
 * (FTRL-Proximal) online learning algorithm for logistic regression, with
 * per-coordinate learning rates and both L1 and L2 regularization. The L1
 * regularization makes the learned weights sparse. It is off by default.
 * <p>
 * For each example it computes the probability p = logistic(w * x + b) and,
 * for each nonzero input element i, the gradient g = (p - y) x_i, with y
 * being 1 for a true label and 0 for a false one. It then updates:
 * <pre>
 *     sigma = (sqrt(n_i + g^2) - sqrt(n_i)) / learningRate
 *     z_i = z_i + g - sigma * w_i
 *     n_i = n_i + g^2
 *     w_i = 0                                        if |z_i| &lt;= l1
 *     w_i = -(z_i - sign(z_i) l1)
 *         / ((learningRateOffset + sqrt(n_i)) / learningRate + l2)  otherwise
 * </pre>
 * The bias is learned the same way, as a weight whose input is always 1.
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
@PublicationReference(
    title = "Ad Click Prediction: a View from the Trenches",
    author = {"H. Brendan McMahan", "Gary Holt", "D. Sculley", "Michael Young",
        "Dietmar Ebner", "Julian Grady", "Lan Nie", "Todd Phillips",
        "Eugene Davydov", "Daniel Golovin", "Sharat Chikkerur", "Dan Liu",
        "Martin Wattenberg", "Arnar Mar Hrafnkelsson", "Tom Boulos",
        "Jeremy Kubica"},
    year = 2013,
    publication = "Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)",
    type = PublicationType.Conference,
    notes = "Algorithm 1",
    url = "http://research.google.com/pubs/pub41159.html")
public class LogisticProximalFollowTheRegularizedLeader
    extends AbstractSupervisedBatchAndIncrementalLearner<Vectorizable, Boolean, LogisticProximalFollowTheRegularizedLeader.Function>
{

    /** The default learning rate is {@value}. */
    public static final double DEFAULT_LEARNING_RATE = 0.1;

    /** The default learning rate offset is {@value}. */
    public static final double DEFAULT_LEARNING_RATE_OFFSET = 1.0;

    /** The default L1 regularization is {@value}, which turns it off. */
    public static final double DEFAULT_L1_REGULARIZATION = 0.0;

    /** The default L2 regularization is {@value}. */
    public static final double DEFAULT_L2_REGULARIZATION = 1.0;

    /** The learning rate (alpha in the paper), which scales the
     *  per-coordinate learning rates. Must be positive. */
    protected double learningRate;

    /** The learning rate offset (beta in the paper), which is added to the
     *  square root of the sum of squared gradients so that the first
     *  per-coordinate learning rates are not too high. Must be
     *  non-negative. */
    protected double learningRateOffset;

    /** The L1 regularization (lambda 1 in the paper), which makes the weights
     *  sparse. Must be non-negative. */
    protected double l1Regularization;

    /** The L2 regularization (lambda 2 in the paper). Must be
     *  non-negative. */
    protected double l2Regularization;

    /**
     * Creates a new {@link LogisticProximalFollowTheRegularizedLeader} with
     * default parameters.
     */
    public LogisticProximalFollowTheRegularizedLeader()
    {
        this(DEFAULT_LEARNING_RATE, DEFAULT_LEARNING_RATE_OFFSET,
            DEFAULT_L1_REGULARIZATION, DEFAULT_L2_REGULARIZATION);
    }

    /**
     * Creates a new {@link LogisticProximalFollowTheRegularizedLeader} with
     * the given parameters.
     *
     * @param   learningRate
     *      The learning rate (alpha in the paper). Must be positive.
     * @param   learningRateOffset
     *      The learning rate offset (beta in the paper). Must be
     *      non-negative.
     * @param   l1Regularization
     *      The L1 regularization (lambda 1 in the paper). Must be
     *      non-negative.
     * @param   l2Regularization
     *      The L2 regularization (lambda 2 in the paper). Must be
     *      non-negative.
     */
    public LogisticProximalFollowTheRegularizedLeader(
        final double learningRate,
        final double learningRateOffset,
        final double l1Regularization,
        final double l2Regularization)
    {
        super();

        this.setLearningRate(learningRate);
        this.setLearningRateOffset(learningRateOffset);
        this.setL1Regularization(l1Regularization);
        this.setL2Regularization(l2Regularization);
    }

    @Override
    public Function createInitialLearnedObject()
    {
        return new Function();
    }

    @Override
    public void update(
        final Function target,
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
        final Function target,
        final Vector input,
        final boolean label)
    {
        if (!target.isInitialized())
        {
            // Initialize to a weight vector of zeros.
            target.initialize(input.getDimensionality());
        }

        // The gradient of the logistic loss with respect to each weight is
        // this error times its input.
        final double actual = label ? 1.0 : 0.0;
        final double error = target.evaluateAsProbability(input) - actual;

        final Vector weights = target.getWeights();
        final Vector cumulativeUpdate = target.getCumulativeUpdate();
        final Vector sumSquaredGradients = target.getSumSquaredGradients();
        for (final VectorEntry entry : input)
        {
            final double x = entry.getValue();
            if (x == 0.0)
            {
                // A zero input has a zero gradient, so its weight is the same.
                continue;
            }

            final int i = entry.getIndex();
            final double gradient = error * x;
            final double sumSquaredOld = sumSquaredGradients.get(i);
            final double sumSquaredNew = sumSquaredOld + gradient * gradient;
            final double cumulativeNew = cumulativeUpdate.get(i) + gradient
                - this.computeSigma(sumSquaredOld, sumSquaredNew)
                * weights.get(i);

            weights.set(i, this.computeWeight(cumulativeNew, sumSquaredNew));
            cumulativeUpdate.set(i, cumulativeNew);
            sumSquaredGradients.set(i, sumSquaredNew);
        }

        // The bias is a weight whose input is always 1.
        final double sumSquaredOld = target.getSumSquaredGradientsBias();
        final double sumSquaredNew = sumSquaredOld + error * error;
        final double cumulativeNew = target.getCumulativeUpdateBias() + error
            - this.computeSigma(sumSquaredOld, sumSquaredNew)
            * target.getBias();
        target.setBias(this.computeWeight(cumulativeNew, sumSquaredNew));
        target.setCumulativeUpdateBias(cumulativeNew);
        target.setSumSquaredGradientsBias(sumSquaredNew);
    }

    /**
     * Computes sigma from the paper: the change in the inverse of the
     * per-coordinate learning rate from one update.
     *
     * @param   sumSquaredOld
     *      The sum of squared gradients for the coordinate before the
     *      update.
     * @param   sumSquaredNew
     *      The sum of squared gradients for the coordinate after the update.
     * @return
     *      The value of sigma.
     */
    protected double computeSigma(
        final double sumSquaredOld,
        final double sumSquaredNew)
    {
        return (Math.sqrt(sumSquaredNew) - Math.sqrt(sumSquaredOld))
            / this.learningRate;
    }

    /**
     * Computes the weight for a coordinate from its cumulative update (z in
     * the paper) and sum of squared gradients (n in the paper). The weight is
     * zero when the magnitude of the cumulative update is no more than the L1
     * regularization.
     *
     * @param   cumulativeUpdate
     *      The cumulative update for the coordinate.
     * @param   sumSquaredGradients
     *      The sum of squared gradients for the coordinate.
     * @return
     *      The weight for the coordinate.
     */
    protected double computeWeight(
        final double cumulativeUpdate,
        final double sumSquaredGradients)
    {
        if (Math.abs(cumulativeUpdate) <= this.l1Regularization)
        {
            // The L1 regularization keeps the weight at zero.
            return 0.0;
        }
        else
        {
            // Shrink the cumulative update towards zero by the L1
            // regularization and scale it by the inverse learning rate plus
            // the L2 regularization.
            return -(cumulativeUpdate
                - Math.signum(cumulativeUpdate) * this.l1Regularization)
                / ((this.learningRateOffset + Math.sqrt(sumSquaredGradients))
                / this.learningRate + this.l2Regularization);
        }
    }

    /**
     * Gets the learning rate (alpha in the paper), which scales the
     * per-coordinate learning rates.
     *
     * @return
     *      The learning rate. Must be positive.
     */
    public double getLearningRate()
    {
        return this.learningRate;
    }

    /**
     * Sets the learning rate (alpha in the paper), which scales the
     * per-coordinate learning rates.
     *
     * @param   learningRate
     *      The learning rate. Must be positive.
     */
    public void setLearningRate(
        final double learningRate)
    {
        ArgumentChecker.assertIsPositive("learningRate", learningRate);
        this.learningRate = learningRate;
    }

    /**
     * Gets the learning rate offset (beta in the paper), which is added to
     * the square root of the sum of squared gradients so that the first
     * per-coordinate learning rates are not too high.
     *
     * @return
     *      The learning rate offset. Must be non-negative.
     */
    public double getLearningRateOffset()
    {
        return this.learningRateOffset;
    }

    /**
     * Sets the learning rate offset (beta in the paper), which is added to
     * the square root of the sum of squared gradients so that the first
     * per-coordinate learning rates are not too high.
     *
     * @param   learningRateOffset
     *      The learning rate offset. Must be non-negative.
     */
    public void setLearningRateOffset(
        final double learningRateOffset)
    {
        ArgumentChecker.assertIsNonNegative(
            "learningRateOffset", learningRateOffset);
        this.learningRateOffset = learningRateOffset;
    }

    /**
     * Gets the L1 regularization (lambda 1 in the paper), which makes the
     * weights sparse.
     *
     * @return
     *      The L1 regularization. Must be non-negative.
     */
    public double getL1Regularization()
    {
        return this.l1Regularization;
    }

    /**
     * Sets the L1 regularization (lambda 1 in the paper), which makes the
     * weights sparse.
     *
     * @param   l1Regularization
     *      The L1 regularization. Must be non-negative.
     */
    public void setL1Regularization(
        final double l1Regularization)
    {
        ArgumentChecker.assertIsNonNegative(
            "l1Regularization", l1Regularization);
        this.l1Regularization = l1Regularization;
    }

    /**
     * Gets the L2 regularization (lambda 2 in the paper).
     *
     * @return
     *      The L2 regularization. Must be non-negative.
     */
    public double getL2Regularization()
    {
        return this.l2Regularization;
    }

    /**
     * Sets the L2 regularization (lambda 2 in the paper).
     *
     * @param   l2Regularization
     *      The L2 regularization. Must be non-negative.
     */
    public void setL2Regularization(
        final double l2Regularization)
    {
        ArgumentChecker.assertIsNonNegative(
            "l2Regularization", l2Regularization);
        this.l2Regularization = l2Regularization;
    }

    /**
     * The linear binary categorizer learned by FTRL-Proximal, which also
     * holds the state that the algorithm needs to keep learning: the
     * cumulative update (z in the paper) and the sum of squared gradients (n
     * in the paper) for each weight and for the bias. Its
     * {@code evaluateAsDouble} is the log-odds of a true label, and
     * {@link #evaluateAsProbability(Vectorizable)} is its probability.
     *
     * @since   4.1.0
     */
    public static class Function
        extends LinearBinaryCategorizer
    {

        /** The cumulative update for each weight (z in the paper). */
        protected Vector cumulativeUpdate;

        /** The sum of squared gradients for each weight (n in the paper). */
        protected Vector sumSquaredGradients;

        /** The cumulative update for the bias. */
        protected double cumulativeUpdateBias;

        /** The sum of squared gradients for the bias. */
        protected double sumSquaredGradientsBias;

        /**
         * Creates a new, uninitialized {@link Function}.
         */
        public Function()
        {
            super();

            this.setCumulativeUpdate(null);
            this.setSumSquaredGradients(null);
            this.setCumulativeUpdateBias(0.0);
            this.setSumSquaredGradientsBias(0.0);
        }

        @Override
        public Function clone()
        {
            final Function clone = (Function) super.clone();
            clone.cumulativeUpdate = ObjectUtil.cloneSafe(
                this.cumulativeUpdate);
            clone.sumSquaredGradients = ObjectUtil.cloneSafe(
                this.sumSquaredGradients);
            return clone;
        }

        /**
         * Initializes the function to zero weights, bias and learning state
         * for inputs of the given dimensionality.
         *
         * @param   dimensionality
         *      The dimensionality of the input. Must be non-negative.
         */
        public void initialize(
            final int dimensionality)
        {
            final VectorFactory<?> vectorFactory =
                VectorFactory.getDenseDefault();
            this.setWeights(vectorFactory.createVector(dimensionality));
            this.setBias(0.0);
            this.setCumulativeUpdate(vectorFactory.createVector(
                dimensionality));
            this.setSumSquaredGradients(vectorFactory.createVector(
                dimensionality));
            this.setCumulativeUpdateBias(0.0);
            this.setSumSquaredGradientsBias(0.0);
        }

        /**
         * Evaluates the probability that the given input has a true label:
         * the logistic function of {@code evaluateAsDouble}.
         *
         * @param   input
         *      The input to evaluate.
         * @return
         *      The probability that the input has a true label.
         */
        public double evaluateAsProbability(
            final Vectorizable input)
        {
            return SigmoidFunction.logistic(this.evaluateAsDouble(input));
        }

        /**
         * Determines whether the function has been initialized, which
         * happens on the first update.
         *
         * @return
         *      True if the function has been initialized; otherwise, false.
         */
        public boolean isInitialized()
        {
            return this.getWeights() != null;
        }

        /**
         * Gets the cumulative update for each weight (z in the paper).
         *
         * @return
         *      The cumulative update for each weight.
         */
        public Vector getCumulativeUpdate()
        {
            return this.cumulativeUpdate;
        }

        /**
         * Sets the cumulative update for each weight (z in the paper).
         *
         * @param   cumulativeUpdate
         *      The cumulative update for each weight.
         */
        public void setCumulativeUpdate(
            final Vector cumulativeUpdate)
        {
            this.cumulativeUpdate = cumulativeUpdate;
        }

        /**
         * Gets the sum of squared gradients for each weight (n in the
         * paper).
         *
         * @return
         *      The sum of squared gradients for each weight.
         */
        public Vector getSumSquaredGradients()
        {
            return this.sumSquaredGradients;
        }

        /**
         * Sets the sum of squared gradients for each weight (n in the
         * paper).
         *
         * @param   sumSquaredGradients
         *      The sum of squared gradients for each weight.
         */
        public void setSumSquaredGradients(
            final Vector sumSquaredGradients)
        {
            this.sumSquaredGradients = sumSquaredGradients;
        }

        /**
         * Gets the cumulative update for the bias.
         *
         * @return
         *      The cumulative update for the bias.
         */
        public double getCumulativeUpdateBias()
        {
            return this.cumulativeUpdateBias;
        }

        /**
         * Sets the cumulative update for the bias.
         *
         * @param   cumulativeUpdateBias
         *      The cumulative update for the bias.
         */
        public void setCumulativeUpdateBias(
            final double cumulativeUpdateBias)
        {
            this.cumulativeUpdateBias = cumulativeUpdateBias;
        }

        /**
         * Gets the sum of squared gradients for the bias.
         *
         * @return
         *      The sum of squared gradients for the bias.
         */
        public double getSumSquaredGradientsBias()
        {
            return this.sumSquaredGradientsBias;
        }

        /**
         * Sets the sum of squared gradients for the bias.
         *
         * @param   sumSquaredGradientsBias
         *      The sum of squared gradients for the bias.
         */
        public void setSumSquaredGradientsBias(
            final double sumSquaredGradientsBias)
        {
            this.sumSquaredGradientsBias = sumSquaredGradientsBias;
        }

    }

}
