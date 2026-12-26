/*
 * File:            TensorFactorizationMachineStochasticGradient.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.algorithm.MeasurablePerformanceAlgorithm;
import gov.sandia.cognition.collection.CollectionUtil;
import gov.sandia.cognition.learning.algorithm.AbstractAnytimeSupervisedBatchLearner;
import gov.sandia.cognition.learning.data.DatasetUtil;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.loss.RegressionLossFunction;
import gov.sandia.cognition.learning.function.loss.SquaredErrorLoss;
import gov.sandia.cognition.math.DifferentiableUnivariateScalarFunction;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.util.ArgumentChecker;
import gov.sandia.cognition.util.DefaultNamedValue;
import gov.sandia.cognition.util.NamedValue;
import gov.sandia.cognition.util.Randomized;
import java.util.ArrayList;
import java.util.Random;

/**
 * Implements the Stochastic Gradient Descent (SGD) algorithm for learning a 
 * higher-order Factorization Machine.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 * @see     TensorFactorizationMachine
 */
public class TensorFactorizationMachineStochasticGradient
    extends AbstractAnytimeSupervisedBatchLearner<Vector, Double, TensorFactorizationMachine>
    implements Randomized, MeasurablePerformanceAlgorithm
{
    
    /** The default for weights enabled is {@value}. */
    public static final boolean DEFAULT_WEIGHTS_ENABLED = true;
    
    /**
     * The default learning rate is {@value}.
     */
    public static final double DEFAULT_LEARNING_RATE = 0.001;
    
    /** The default loss function is squared error. */
    public static final RegressionLossFunction DEFAULT_LOSS_FUNCTION = SquaredErrorLoss.getInstance();
    
    /** True if the linear weight term is enabled. */
    protected boolean weightsEnabled;

    /** The number of factors to do for each n-way interaction, starting with 
     *  2-way. */
    protected int[] factorCountPerWay;
    
    /** Regularization for bias term. */
    protected double biasRegularization;
    
    /** Regularization for linear terms. */
    protected double weightRegularization;
    
    /** Regularization for each way of factors. */
    protected double[] regularizationPerWay;

    /**
     * The learning rate for the algorithm. Must be positive.
     */
    protected double learningRate;
    
    /** The standard deviation for initializing the factors. Cannot be negative.
     */
    protected double[] seedScalePerWay;
    
    /** The loss function to optimize. */
    protected RegressionLossFunction lossFunction;
    
    /** Activation function for output. Null means it is linear. */
    protected DifferentiableUnivariateScalarFunction activationFunction;
    
    /** The random number generator to use. */
    protected Random random;
    
    /** The current factorization machine output learned by the algorithm. */
    protected transient TensorFactorizationMachine result;
    
    /** The input data represented as a list for fast access. */
    protected transient ArrayList<? extends InputOutputPair<? extends Vector, Double>> dataList;
        
    /** The sum of weights across the data. For unweighted data this is the
     *  size of the data list. */
    protected transient double weightSum;
    
    /** Contains regularization weights for each parameter in the parameter
     *  vector of the factorization machine. */
    protected transient Vector regularizationMask;
    
    /** The total error for the current iteration. */
    protected transient double totalError;
    
    /** The total change in factorization machine parameters for the current
     *  iteration. */
    protected transient double totalChange;

    
// TODO: Default constructor.
    
    /**
     * Creates a learner. Each per-way array starts with two-way
     * interactions and has one entry for each successive order.
     *
     * @param factorCountPerWay Number of factors for each order.
     * @param biasRegularization Penalty coefficient for the bias.
     * @param weightRegularization Penalty coefficient for linear weights.
     * @param regularizationPerWay Penalty coefficients for the factors.
     * @param learningRate Step size before example weighting.
     * @param seedScalePerWay Initial factor standard deviations.
     * @param maxIterations Maximum number of passes. Must be positive.
     * @param random Random generator for factor initialization.
     * @since 4.1.0
     */
    public TensorFactorizationMachineStochasticGradient(
        final int[] factorCountPerWay,
        final double biasRegularization,
        final double weightRegularization,
        final double[] regularizationPerWay,
        final double learningRate,
        final double[] seedScalePerWay,
        final int maxIterations,
        final Random random)
    {
        super(maxIterations);
        
        this.weightsEnabled = DEFAULT_WEIGHTS_ENABLED;
        this.factorCountPerWay = factorCountPerWay;
        this.biasRegularization = biasRegularization;
        this.weightRegularization = weightRegularization;
        this.regularizationPerWay = regularizationPerWay;
        this.learningRate = learningRate;
        this.seedScalePerWay = seedScalePerWay;
        this.lossFunction = DEFAULT_LOSS_FUNCTION;
        this.random = random;
    }
    
    @Override
    protected boolean initializeAlgorithm()
    {
        // Initialize the weight vectors.
        int dimensionality = DatasetUtil.getInputDimensionality(this.data);
        
        // Initialize the factorization.
        this.result = new TensorFactorizationMachine(
            dimensionality, this.factorCountPerWay);
        this.result.setActivationFunction(this.getActivationFunction());
        
        if (!this.weightsEnabled)
        {
            this.result.setWeights(null);
        }
        
        int wayIndex = -1;
        for (final Matrix factors : this.result.getFactorsPerWay())
        {
            wayIndex++;
            if (factors == null)
            {
                continue;
            }

            // Initialize the factors to small random gaussian values.
            final int factorCount = factors.getNumRows();
            final double seedScale = this.seedScalePerWay[wayIndex];
            for (int i = 0; i < dimensionality; i++)
            {
                for (int j = 0; j < factorCount; j++)
                {
                    factors.setElement(j, i, 
                        seedScale * this.random.nextGaussian());
                }
            }
        }
        
        this.regularizationMask = VectorFactory.getDenseDefault().createVector(result.getParameterCount());
        this.regularizationMask.set(0, this.biasRegularization);
        int index = 1;
        if (this.weightsEnabled)
        {
            for (int i = 0; i < dimensionality; i++)
            {
                this.regularizationMask.set(index, this.weightRegularization);
                index++;
            }
        }
        for (int way = 0; way < this.factorCountPerWay.length; way++)
        {
            final int factorCount = this.factorCountPerWay[way];
            final double factorRegularization = this.regularizationPerWay[way];
            for (int i = 0; i < factorCount; i++)
            {
                for (int j = 0; j < dimensionality; j++)
                {
                    this.regularizationMask.set(index, factorRegularization);
                    index++;
                }
            }
        }
        
        this.dataList = CollectionUtil.asArrayList(this.data);
        this.weightSum = DatasetUtil.sumWeights(this.dataList);
        this.totalError = 0.0;
        this.totalChange = 0.0;
        
        return true;
    }

    @Override
    protected boolean step()
    {
        this.totalError = 0.0;
        this.totalChange = 0.0;
        
// TODO: Should there be a more general SGD harness that does permutation of
// the order and block SGD?
        for (final InputOutputPair<? extends Vector, Double> example 
            : this.dataList)
        {
            this.update(example);
        }
// TODO: Stopping conditions.
        return true;
    }
    
    /**
     * Performs a single update of step of the stochastic gradient descent
     * by updating according to the given example.
     * 
     * @param   example 
     *      The example to do a stochastic gradient step for.
     */
    protected void update(
        final InputOutputPair<? extends Vector, Double> example)
    {
        final Vector input = example.getInput();
        final double label = example.getOutput();
        final double weight = DatasetUtil.getWeight(example);
        final double rawOutput = this.result.evaluateWithoutActivation(input);
        final double prediction = this.result.activationFunction == null
            ? rawOutput 
            : this.result.activationFunction.evaluate(rawOutput);
        
        final double loss = this.lossFunction.evaluate(prediction, label);
        double multiplier = this.lossFunction.differentiate(prediction, label);

        if (this.activationFunction != null)
        {
            multiplier *= this.activationFunction.differentiate(rawOutput);
        }
        
        // Compute the step size for this example.
        final double stepSize = this.learningRate * weight;
        
        // The multiplier already includes the activation derivative.
        final Vector delta =
            this.result.computeParameterGradientWithoutActivation(input);
        delta.scaleEquals(-stepSize * multiplier);
        delta.scaledPlusEquals(-stepSize, 
            this.result.getActiveParameterVector(input).dotTimes(
                this.regularizationMask));
        this.result.incrementParameterVector(delta);
        
        this.totalChange += delta.norm1();
        this.totalError += weight * loss;
    }

    @Override
    protected void cleanupAlgorithm()
    {
        this.dataList = null;
    }
    
    @Override
    public TensorFactorizationMachine getResult()
    {
        return this.result;
    }

    /**
     * Gets the total change from the current iteration.
     * 
     * @return 
     *      The total change in the parameters of the factorization machine.
     */
    public double getTotalChange()
    {
        return this.totalChange;
    }
    
    /**
     * Gets the weighted sum of losses from the current iteration.
     * 
     * @return 
     *      The weighted sum of losses.
     */
    public double getTotalError()
    {
        return this.totalError;
    }
    
    /**
     * Gets the regularization penalty term for the current result. It
     * computes the squared 2-norm of the parameters of the factorization
     * machine, each multiplied with their appropriate regularization weight.
     * 
     * @return 
     *      The regularization penalty term for the objective.
     */
    public double getRegularizationPenalty()
    {
        final Vector parameters = this.result.convertToVector();
        return parameters.dotTimes(parameters).dot(this.regularizationMask);
    }
    
    /**
     * Gets the weighted mean loss at the time of each update plus half
     * the regularization penalty at the end of the iteration.
     * 
     * @return 
     *      The value of the optimization objective.
     */
    public double getObjective()
    {
        return this.getTotalError() / this.weightSum
            + 0.5 * this.getRegularizationPenalty();
    }
    
    @Override
    public NamedValue<? extends Number> getPerformance()
    {
        return DefaultNamedValue.create("objective", this.getObjective());
    }
    
    /**
     * Gets whether or not the linear weight term is enabled. If it is not
     * enabled, it will default to a zero vector and not be updated.
     * 
     * @return 
     *      True if the linear term is enabled, otherwise false.
     */
    public boolean isWeightsEnabled()
    {
        return this.weightsEnabled;
    }

    /**
     * Sets whether or not the linear weight term is enabled. If it is not
     * enabled, it will default to a zero vector and not be updated.
     * 
     * @param   weightsEnabled 
     *      True if the linear term is enabled, otherwise false.
     */
    public void setWeightsEnabled(
        final boolean weightsEnabled)
    {
        this.weightsEnabled = weightsEnabled;
    }
    
    /**
     * Gets the activation function to use for the factorization machine output
     * value. Null means linear activation.
     * 
     * @return 
     *      The activation function to use in the factorization machine. Null
     *      means linear activation.
     */
    public DifferentiableUnivariateScalarFunction getActivationFunction()
    {
        return this.activationFunction;
    }

    /**
     * Sets the activation function to use for the factorization machine output
     * value. Null means linear activation.
     * 
     * @param   activationFunction 
     *      The activation function to use in the factorization machine. Null
     *      means linear activation.
     */
    public void setActivationFunction(
        final DifferentiableUnivariateScalarFunction activationFunction)
    {
        this.activationFunction = activationFunction;
    }
    
    /**
     * Gets the loss function to optimize.
     * 
     * @return 
     *      The loss function.
     */
    public RegressionLossFunction getLossFunction()
    {
        return this.lossFunction;
    }

    /**
     * Sets the loss function to optimize.
     * 
     * @param   lossFunction 
     *      The loss function. Cannot be null.
     */
    public void setLossFunction(
        final RegressionLossFunction lossFunction)
    {
        ArgumentChecker.assertIsNotNull("lossFunction", lossFunction);
        this.lossFunction = lossFunction;
    }

    @Override
    public Random getRandom()
    {
        return this.random;
    }

    @Override
    public void setRandom(
        final Random random)
    {
        this.random = random;
    }
    
}
