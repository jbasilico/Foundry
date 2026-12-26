/*
 * File:            StochasticGradientDescent.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.algorithm.initializer.AlgorithmInitializer;
import gov.sandia.cognition.algorithm.initializer.PrototypeInitializer;
import gov.sandia.cognition.collection.CollectionUtil;
import gov.sandia.cognition.learning.algorithm.AbstractAnytimeBatchLearner;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.DifferentiableCostFunction;
import gov.sandia.cognition.math.Permutation;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.util.ArgumentChecker;
import gov.sandia.cognition.util.Randomized;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Implements a general stochastic gradient descent (SGD) algorithm.
 * 
 * @param <InputType>
 *      The type of input for the evaluator to optimize.
 * @param <OutputType>
 *      The type of output of the evaluator to optimize.
 * @param <DataType>
 *      The type of dataset to perform SGD over.
 * @param <ResultType>
 *      The type of the learned result evaluator.
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class StochasticGradientDescent<InputType, OutputType, DataType extends Collection<? extends InputOutputPair<? extends InputType, OutputType>>, ResultType extends ParameterGradientEvaluator<? super InputType, ? extends OutputType, Vector>>
    extends AbstractAnytimeBatchLearner<DataType, ResultType>
    implements Randomized
{
    
    /** The default maximum number of iterations is {@value}. */
    public static final int DEFAULT_MAX_ITERATIONS = 100;
    
    /** The default learning rate is {@value}. */
    public static final double DEFAULT_LEARNING_RATE = 0.1;
    
    /** The default minimum change is {@value}. */
    public static final double DEFAULT_MIN_CHANGE = 1e-5;
    
    /** The cost function to optimize. */
    protected DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction;
    
    /** The initial model, which is used to start the algorithm. */
    protected AlgorithmInitializer<? super DataType, ? extends ResultType> initializer;
    
    /** The learning rate to use. Must be greater than 0. */
    protected double learningRate;
    
    /** The minimum change to keep running the algorithm. */
    protected double minChange;
    
    /** Random number generator to use. */
    protected Random random;
    
    /** The resulting of learning, which is an evaluator that can also compute a gradient. */
    protected transient ResultType result;
    
    /** The input data in a random order. */
    protected transient List<InputOutputPair<? extends InputType, OutputType>> dataList;
    
    /**
     * Creates a new {@link StochasticGradientDescent} with default parameters.
     */
    public StochasticGradientDescent()
    {
        this(null, null, DEFAULT_MAX_ITERATIONS, DEFAULT_LEARNING_RATE,
            DEFAULT_MIN_CHANGE, new Random());
    }
    
    /**
     * Creates a new {@link StochasticGradientDescent} with the given 
     * parameters.
     * 
     * @param   costFunction
     *      The cost function to optimize.
     * @param   initializer
     *      The initializer for the model.
     * @param   maxIterations
     *      The maximum number of iterations.
     * @param   learningRate
     *      The learning rate (step size). Must be greater than 0.
     * @param   minChange
     *      The minimum total change per pass. Cannot be negative.
     * @param   random 
     *      Random number generator to use.
     */
    public StochasticGradientDescent(
        final DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction,
        final AlgorithmInitializer<? super DataType, ? extends ResultType> initializer,
        final int maxIterations,
        final double learningRate,
        final double minChange,
        final Random random)
    {
        super(maxIterations);
        
        this.setCostFunction(costFunction);
        this.setInitializer(initializer);
        this.setLearningRate(learningRate);
        this.setMinChange(minChange);
        this.setRandom(random);
    }
    
    @Override
    protected boolean initializeAlgorithm()
    {
        if (CollectionUtil.isEmpty(this.data))
        {
            // Can't do SGD with empty data.
            this.result = null;
            return false;
        }
        
        // Create a copy of the initial object to learn.
        this.result = this.initializer.createInitial(this.data);
        
        // Create a random ordering of the data.
        this.dataList = Permutation.createReordering(this.data, this.random);
        
        return true;
    }

    @Override
    protected boolean step()
    {
        // Keep track of the total change.
        double totalChange = 0.0;
        
        // Choose the examples and perform the updates.
        for (final InputOutputPair<? extends InputType, OutputType> example
            : this.chooseExamples())
        {
            totalChange += this.step(example);
        }
// TODO: Support learning rate schedules?
        return totalChange > this.minChange;
    }
    
    /**
     * Take one step of SGD on a single example.
     * 
     * @param   example
     *      The example to update using.
     * @return 
     *      The change in the parameters from the step.
     */
    protected double step(
        final InputOutputPair<? extends InputType, OutputType> example)
    {
        this.costFunction.setCostParameters(Collections.singletonList(example));
        final Vector gradient = this.costFunction.computeParameterGradient(
            this.result);

        // Apply the learning rate and negate since we want to do a descent 
        // step.
        gradient.scaleEquals(-this.learningRate);

        final double change = gradient.norm2();
        this.result.incrementParameterVector(gradient);
        
        return change;
    }
    
    /**
     * Method to choose the examples to use in the iteration.
     * 
     * @return 
     *      The collection of examples to use in the next iteration.
     */
    protected Collection<InputOutputPair<? extends InputType, OutputType>> chooseExamples()
    {
        return this.dataList;
    }

    @Override
    protected void cleanupAlgorithm()
    {
        this.dataList = null;
    }

    @Override
    public ResultType getResult()
    {
        return this.result;
    }

    /**
     * Gets the cost function to optimize.
     * 
     * @return 
     *      The cost function.
     */
    public DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> getCostFunction()
    {
        return this.costFunction;
    }

    /**
     * Sets the cost function to optimize.
     * 
     * @param   costFunction 
     *      The cost function.
     */
    public void setCostFunction(
        DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction)
    {
        this.costFunction = costFunction;
    }

    /**
     * Gets the initializer for the model to optimize.
     * 
     * @return 
     *      The initializer.
     */
    public AlgorithmInitializer<? super DataType, ? extends ResultType> getInitializer()
    {
        return this.initializer;
    }

    /**
     * Sets the initializer for the model to optimize.
     * 
     * @param   initializer 
     *      The initializer.
     */
    public void setInitializer(
        AlgorithmInitializer<? super DataType, ? extends ResultType> initializer)
    {
        this.initializer = initializer;
    }
    
    /**
     * Sets the initial object to perform gradient descent on. It will be cloned
     * for learning, so it must have a valid clone method.
     * 
     * @param   initial 
     *      The initial object to learn from.
     */
    public void setInitial(
        final ResultType initial)
    {
        this.initializer = new PrototypeInitializer<>(initial);
    }

    /**
     * Sets the learning rate. This is the scalar value applied to the
     * gradient that determines how much of a step to take in each update.
     * 
     * @return
     *      The learning rate. Must be greater than 0.
     */
    public double getLearningRate()
    {
        return this.learningRate;
    }

    /**
     * Sets the learning rate. This is the scalar value applied to the
     * gradient that determines how much of a step to take in each update.
     * 
     * @param   learningRate 
     *      The learning rate. Must be greater than 0.
     */
    public void setLearningRate(
        final double learningRate)
    {
        ArgumentChecker.assertIsPositive("learningRate", learningRate);
        this.learningRate = learningRate;
    }

    /**
     * Gets the minimum change to allow before stopping.
     * 
     * @return
     *      The minimum total change per pass. Cannot be negative.
     */
    public double getMinChange()
    {
        return this.minChange;
    }
    
    /**
     * Sets the minimum change to allow before stopping.
     * 
     * @param   minChange
     *      The minimum total change per pass. Cannot be negative.
     */
    public void setMinChange(
        final double minChange)
    {
        ArgumentChecker.assertIsNonNegative("minChange", minChange);
        this.minChange = minChange;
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
